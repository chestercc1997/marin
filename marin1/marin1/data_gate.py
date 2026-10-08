"""Bind a new recipe to measured, checksum-verified token-cache readiness."""
import hashlib
import json
import math
from pathlib import Path


def validate_data_gate(recipe, manifest, sampling_plan):
    contract = json.loads(Path(recipe).read_text())
    gate = contract.get('data_gate')
    if not gate:
        return
    manifest = Path(manifest)
    marker = manifest.parent / 'TRAINING_READY.json'
    if not marker.is_file():
        raise ValueError('8x token cache is not ready: TRAINING_READY.json missing')
    ready = json.loads(marker.read_text())
    if ready.get('state') != 'READY' or ready.get('training_ready') is not True:
        raise ValueError('8x token cache is not ready')
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    expected = {'data_manifest_sha256': digest(manifest),
                'subset_contract_sha256': gate['subset_contract_sha256'],
                'sampling_plan_sha256': digest(sampling_plan)}
    if any(ready.get(key) != value for key, value in expected.items()):
        raise ValueError('8x cache readiness identity differs from the selected data/sampling plan')
    audit = json.loads((manifest.parent / 'TOKEN_BUDGET_AUDIT.json').read_text())
    if ready.get('token_budget_audit_sha256') != digest(manifest.parent / 'TOKEN_BUDGET_AUDIT.json'):
        raise ValueError('8x token budget audit checksum differs from readiness marker')
    if (audit.get('passed') is not True or audit.get('training_samples') != gate['training_samples']
            or audit.get('sampling_plan_sha256') != expected['sampling_plan_sha256']):
        raise ValueError('8x actual token budget and 25% margin have not passed validation')
    weights = contract['shared']['data_mixture_weights']
    if set(audit['components']) != set(weights):
        raise ValueError('8x token budget component set differs from recipe')
    data = json.loads(manifest.read_text())
    if data.get('subset_contract_sha256') != expected['subset_contract_sha256']:
        raise ValueError('8x manifest source subset differs from recipe')
    plan = json.loads(Path(sampling_plan).read_text())
    block = plan['block_size']
    if gate['training_samples'] % block or plan['blocks'] * block != gate['training_samples']:
        raise ValueError('8x sampling plan length differs from the full schedule')
    weight_sum = sum(weights.values())
    counts = {name: int(weight / weight_sum * block) for name, weight in weights.items()}
    largest = max(counts, key=counts.get)
    counts[largest] += block - sum(counts.values())
    for name, evidence in audit['components'].items():
        actual = sum(entry['token_count'] for entry in data['components'][name])
        required = counts[name] * plan['blocks'] * contract['shared']['sequence_length']
        margin = math.ceil(required * gate['minimum_margin'])
        if (evidence.get('passed') is not True or actual != evidence['actual_tokens']
                or evidence['required_tokens_with_25pct_margin'] != margin
                or actual < margin):
            raise ValueError('8x component token margin failed: ' + name)
