from src.provwm.payload.model_id import encode_model_id, decode_model_id, PROVIDERS
print(f"{len(PROVIDERS)} providers loaded")
for prov, var in [("stability","sd1.5"), ("openai","dalle3"), ("nope","nope")]:
    c = encode_model_id(prov, var)
    print(f"{prov}/{var} -> {c} -> {decode_model_id(c)}")