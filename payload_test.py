from provwm.payload.keywords import encode_keywords, decode_keywords
code = encode_keywords(["art", "portrait", "zxqwOOV"])   # art=rank0→idx1, portrait=rank4→idx5, OOV→0
print(f"code: {code}")
print("decoded:", decode_keywords(code))   # ['art', 'portrait', None]
print("padding:", decode_keywords(encode_keywords(["art"])))  # ['art', None, None]

from provwm.payload.keywords import extract_and_encode
print("end-to-end:", decode_keywords(extract_and_encode("a python snake wearing glasses, digital art")))