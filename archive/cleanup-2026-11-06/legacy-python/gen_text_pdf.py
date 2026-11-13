# Generate a minimal valid single-page text PDF (ASCII) for pipeline testing.
import os

ROOT = r"c:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch"
OUT_DIR = os.path.join(ROOT, "target", "accept_text_corpus")
os.makedirs(OUT_DIR, exist_ok=True)

stream = (
    b"BT /F1 12 Tf 72 720 Td (This is a test line for semantic search.) Tj ET\n"
    b"BT /F1 12 Tf 72 700 Td (Second line with words about embeddings and retrieval.) Tj ET\n"
)
objs = [
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj",
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj",
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj",
    b"4 0 obj<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"endstream endobj",
    b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj",
]

out = b"%PDF-1.4\n"
offsets = [0]
for o in objs:
    offsets.append(len(out))
    out += o + b"\n"
xref = len(out)
out += b"xref\n0 %d\n" % len(offsets)
out += b"0000000000 65535 f \n"
for off in offsets[1:]:
    out += b"%010d 00000 n \n" % off
out += b"trailer\n<</Size %d/Root 1 0 R>>\n" % len(offsets)
out += b"startxref\n%d\n%%%%EOF\n" % xref

path = os.path.join(OUT_DIR, "text-test.pdf")
with open(path, "wb") as f:
    f.write(out)
print("wrote", path, len(out), "bytes")
