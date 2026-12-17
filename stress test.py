import hashlib
def h(text, alg="sha256"): return hashlib.new(alg, text.encode()).hexdigest()
original = "SUPPLY AGREEMENT\nPrice: EUR 50,000\nDelivery: 30 days\n"
later    = original.replace("\n", "\r\n")
changed  = original.replace("50,000", "60,000")
recorded = h(original)   # stands in for the anchored value (no blockchain used)
print("TEST 1: original reappears (demo reference = SHA-256 of original)")
for name, t in [("original", original), ("reformatted", later), ("price changed", changed)]:
    print(f"  {name:14} {h(t)[:24]}  {'MATCH' if h(t)==recorded else 'NO MATCH'}")
print("\nTEST 2: same file, old and current algorithm")
for a in ("sha1", "sha256"):
    print(f"  {a:7} {len(h(original,a))*4} bits  {h(original,a)}")
print("\nTEST 3: one party can prepare several drafts")
for days in (30, 45, 60):
    print(f"  draft {days} days  {h(original.replace('30 days', f'{days} days'))[:24]}")