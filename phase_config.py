"""
Phase A config: stores locked parameters from ablation experiments (B5, B6).
Phase B scripts read this config to use the determined optimal N and regime.
"""

import json
from pathlib import Path

CONFIG_PATH = Path('config/phase_a_locked.json')

DEFAULTS = {
    'N': 32,
    'S': 16,
    'regime': 'all',
    'locked': False,
}


def load_config():
    """Load Phase A config, or return defaults if not yet locked."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return DEFAULTS.copy()


def save_config(N: int, S: int, regime: str):
    """Lock Phase A parameters after ablation experiments complete."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config = {'N': N, 'S': S, 'regime': regime, 'locked': True}
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config, f, indent=2)
    print(f'Phase A config locked: N={N}, S={S}, regime={regime}')
    print(f'Saved to {CONFIG_PATH}')
    return config
