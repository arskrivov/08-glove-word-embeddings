import base64, bz2
from wikipedia_pb2 import Page

with bz2.open("output_file/part-00027.bz2", "rb") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        page = Page()
        page.ParseFromString(base64.b64decode(line))
        print("title:", page.title)
        print("text preview:", page.revision[0].text if page.revision else "")
        print("---")
        break