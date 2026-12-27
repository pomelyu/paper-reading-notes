---
name: datalab-convert
description: Convert PDFs to Markdown using Datalab CLI in accurate mode. Use for PDF-to-Markdown requests and before reading PDFs for paper-reading notes.
---

# Datalab conversion

Check `datalab convert --help`. If missing, install the [official SDK](https://github.com/datalab-to/sdk)
with `pip install datalab-python-sdk`. Check that `DATALAB_API_KEY` is set
without printing or storing the key. Conversion uploads the PDF to Datalab
and may incur charges.

Set INPUT_FILE to the local PDF path and OUTPUT_FOLDER to the destination.
For paper notes use a fresh staging directory (`OUTPUT_FOLDER=$(mktemp -d)`).

```sh
datalab convert --mode accurate -o "$OUTPUT_FOLDER" --format markdown "$INPUT_FILE"
```

Check the CLI result and locate the nonempty Markdown recursively under
OUTPUT_FOLDER, typically `<stem>/<stem>.md`. Check the title and final pages
against the PDF. Report incomplete or failed conversions and stop.

For paper notes, copy the contents of the Markdown file's directory into
the note's `resources/`, preserving relative asset paths. Name the main
file `paper.md`. Avoid overwriting unrelated files. Verify that
`resources/paper.md` is nonempty and local image links resolve.
