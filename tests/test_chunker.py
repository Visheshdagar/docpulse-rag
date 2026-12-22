from docpulse.chunker import chunk_document, split_sections


def test_split_sections_preserves_headings() -> None:
    md = "# Title\nIntro line.\n\n## Details\nBody one.\n\n## Next\nBody two."
    sections = split_sections(md)
    assert len(sections) == 3
    assert sections[0][0] == "Title"
    assert sections[1][0] == "Details"
    assert sections[2][0] == "Next"


def test_chunk_document_sliding_overlap() -> None:
    words = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_document(
        doc_id="sample",
        title="Sample",
        content=f"## Long Section\n{words}",
        chunk_size_words=50,
        chunk_overlap_words=10,
    )
    assert len(chunks) == 3
    assert chunks[0].section == "Long Section"
    # Overlap of 10 words between chunk 0 tail and chunk 1 head
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_chunk_document_validates_bounds() -> None:
    try:
        chunk_document("d", "T", "## S\nhello world", chunk_size_words=10, chunk_overlap_words=10)
        assert False, "Expected ValueError"
    except ValueError:
        pass
