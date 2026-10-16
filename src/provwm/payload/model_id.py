import csv
from pathlib import Path

PROVIDER_BITS = 6
VARIANT_BITS = 4
MODEL_ID_BITS = PROVIDER_BITS + VARIANT_BITS  # 10

_PROVIDER_MASK = (1 << PROVIDER_BITS) - 1
_VARIANT_MASK = (1 << VARIANT_BITS) - 1

_MAX_PROVIDER_CODE = (1 << PROVIDER_BITS) - 1   # 63
_MAX_VARIANT_CODE = (1 << VARIANT_BITS) - 1     # 15

_DEFAULT_REGISTRY = Path(__file__).resolve().parents[3] / "data" / "model_registry.csv"


def _load_registry(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"model registry not found: {path}")

    providers: dict[str, int] = {}
    variants: dict[str, dict[str, int]] = {}
    provider_code_to_name: dict[int, str] = {}

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"provider", "provider_code", "variant", "variant_code"}
        if set(reader.fieldnames or []) < required:
            raise ValueError(f"registry columns must include {required}, got {reader.fieldnames}")

        for i, row in enumerate(reader, start=2):  # row 1 is the header
            prov = row["provider"].strip()
            var = row["variant"].strip()
            try:
                p_code = int(row["provider_code"])
                v_code = int(row["variant_code"])
            except ValueError:
                raise ValueError(f"row {i}: provider_code/variant_code must be integers")

            if not 0 <= p_code <= _MAX_PROVIDER_CODE:
                raise ValueError(f"row {i}: provider_code {p_code} out of range 0..{_MAX_PROVIDER_CODE}")
            if not 0 <= v_code <= _MAX_VARIANT_CODE:
                raise ValueError(f"row {i}: variant_code {v_code} out of range 0..{_MAX_VARIANT_CODE}")

            # provider name <-> code must be 1:1
            if prov in providers and providers[prov] != p_code:
                raise ValueError(f"row {i}: provider '{prov}' has conflicting codes "
                                 f"{providers[prov]} and {p_code}")
            if p_code in provider_code_to_name and provider_code_to_name[p_code] != prov:
                raise ValueError(f"row {i}: provider_code {p_code} reused by "
                                 f"'{provider_code_to_name[p_code]}' and '{prov}'")
            providers[prov] = p_code
            provider_code_to_name[p_code] = prov

            # variant code must be unique within its provider
            pvar = variants.setdefault(prov, {})
            if var in pvar and pvar[var] != v_code:
                raise ValueError(f"row {i}: variant '{var}' under '{prov}' has conflicting codes")
            if v_code in pvar.values() and pvar.get(var) != v_code:
                clash = next(k for k, x in pvar.items() if x == v_code)
                raise ValueError(f"row {i}: variant_code {v_code} under '{prov}' reused by "
                                 f"'{clash}' and '{var}'")
            pvar[var] = v_code

    # structural requirements
    if providers.get("unknown") != 0:
        raise ValueError("registry must define provider 'unknown' with code 0")
    for prov, pvar in variants.items():
        if pvar.get("unknown") != 0:
            raise ValueError(f"provider '{prov}' must define variant 'unknown' with code 0")

    return providers, variants


PROVIDERS, VARIANTS = _load_registry(_DEFAULT_REGISTRY)


def encode_model_id(provider: str, variant: str) -> int:
    p = PROVIDERS.get(provider, 0)
    v = VARIANTS.get(provider, {}).get(variant, 0)
    return (p << VARIANT_BITS) | v


def decode_model_id(code: int) -> tuple[str, str]:
    if not 0 <= code < (1 << MODEL_ID_BITS):
        raise ValueError(f"code {code} out of range for {MODEL_ID_BITS}-bit field")
    p_code = (code >> VARIANT_BITS) & _PROVIDER_MASK
    v_code = code & _VARIANT_MASK
    provider = next((k for k, x in PROVIDERS.items() if x == p_code), "unknown")
    variant = next((k for k, x in VARIANTS.get(provider, {}).items() if x == v_code), "unknown")
    return provider, variant