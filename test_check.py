from die_waarheid.src.security import SecurityValidator
v = SecurityValidator()

# Test 1: Afrikaans text with &
try:
    result = v.sanitize_text_input("Jy & ek het gister ses", max_length=100)
    print(f"Test1 result: {repr(result)}")
    print(f"Test1 pass: {'Jy' in result and 'gesels' in result}")
except Exception as e:
    print(f"Test1 error: {type(e).__name__}: {e}")

# Test 2: injection event details
try:
    try:
        v.sanitize_text_input("<script>secret</script>")
    except Exception as e:
        pass
    event = v.security_events[-1]
    details = event["details"]
    print(f"Test2 event details: {details}")
    print(f"Test2 pass: {'input' not in details and 'input_sha256_16' in details}")
except Exception as e:
    print(f"Test2 error: {type(e).__name__}: {e}")

# Test 3: MP4 signature
content = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
ok, message = v.validate_file_upload(content, "clip.mp4", [".mp4"])
print(f"Test3 result: ok={ok}, message={message}")

# Test 4: audio with script-like bytes
def _wav(payload=b""):
    return b"RIFF" + (36 + len(payload)).to_bytes(4, "little") + b"WAVE" + payload

content = _wav(b"\x00<%<script\x00" + b"\x01" * 64)
ok, message = v.validate_file_upload(content, "note.wav", [".wav"])
print(f"Test4 result: ok={ok}, message={message}")
