from backend.app.chunking import chunk_documents


def test_section_chunking_preserves_source_and_section() -> None:
    documents = {
        "returns_policy.md": """
# Returns Policy

## Return Window

Eligible items may be returned within 30 days of delivery.
"""
    }

    chunks = chunk_documents(documents, strategy="section", chunk_size=20, overlap=5)

    assert len(chunks) == 1
    assert chunks[0].source == "returns_policy.md"
    assert chunks[0].section == "Return Window"
    assert "30 days" in chunks[0].text


def test_fixed_chunking_uses_overlap() -> None:
    documents = {"doc.md": "one two three four five six seven eight nine ten"}

    chunks = chunk_documents(documents, strategy="fixed", chunk_size=5, overlap=2)

    assert len(chunks) == 3
    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "four five six seven eight"
