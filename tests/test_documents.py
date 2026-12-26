import unittest

from src.chunking.documents import MAX_CHARS, chunk_document, embedding_text


def outline(chunks):
    return [(c.symbol_name, c.start_line, c.end_line) for c in chunks]


class DocumentChunkTests(unittest.TestCase):
    def test_markdown_sections_keep_heading_path_and_original_lines(self):
        source = "# Tool\r\n\r\nIntro.\r\n\r\n## Install\r\n\r\npip install tool\r\n\r\nUsage\r\n-----\r\nRun it.\r\n"
        chunks = chunk_document("repo", "README.md", source)
        self.assertEqual(outline(chunks), [("Tool", 1, 3), ("Tool > Install", 5, 7), ("Tool > Usage", 9, 11)])
        self.assertEqual(chunks[1].content, "## Install\r\n\r\npip install tool\r\n")
        self.assertEqual((chunks[1].language, chunks[1].chunk_type, chunks[1].parent_symbol),
                         ("markdown", "section", "Tool"))
        self.assertEqual(embedding_text(chunks[1]), "Tool > Install\n" + chunks[1].content)

    def test_comments_in_code_fences_are_not_headings(self):
        source = "# A\n\n````sh\n```\n# not a heading\n````\n\n~~~\n# nor this\n~~~\n\n# B\ntext\n"
        self.assertEqual(outline(chunk_document("r", "a.md", source)), [("A", 1, 10), ("B", 12, 13)])

    def test_front_matter_tables_and_rules_are_not_headings(self):
        source = "---\ntitle: x\n---\n# A\n\n| a |\n|---|\n\n- item\n---\n\npara\n\n---\nend\n"
        self.assertEqual(outline(chunk_document("r", "a.md", source)), [("A", 1, 15)])

    def test_setext_headings_may_start_with_a_version_number(self):
        source = "# Log\n\n1.0.2 / 2015-10-07\n---\n\n- a\n\n1.0.1 (2015)\n---\n\n- b\n\n1. item\n---\n\n2)\n---\n"
        self.assertEqual(outline(chunk_document("r", "a.md", source)),
                         [("Log > 1.0.2 / 2015-10-07", 1, 6), ("Log > 1.0.1 (2015)", 8, 17)])

    def test_rst_levels_follow_adornment_style(self):
        source = ("====\nTool\n====\n\nIntro.\n\nInstall\n-------\n\n::\n\n    indented\n    --------\n\n"
                  "Extra\n+++++\nmore\n\nUsage\n-----\nrun\n")
        chunks = chunk_document("r", "docs/index.rst", source)
        self.assertEqual(outline(chunks), [("Tool", 1, 5), ("Tool > Install", 7, 13),
                                           ("Tool > Install > Extra", 15, 17), ("Tool > Usage", 19, 21)])

    def test_bare_heading_joins_its_first_subsection(self):
        chunks = chunk_document("r", "a.md", "# A\n\n## B\ntext\n\n## C\nmore\n")
        self.assertEqual(outline(chunks), [("A > B", 1, 4), ("A > C", 6, 7)])

    def test_long_sections_split_without_losing_or_repeating_lines(self):
        source = "# A\n\n" + "".join(f"Paragraph {i} " + "x" * 200 + "\n\n" for i in range(30))
        source += "".join(f"row {i} " + "y" * 100 + "\n" for i in range(40))
        chunks = chunk_document("r", "a.md", source)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c.content) <= MAX_CHARS and c.symbol_name == "A" for c in chunks))
        covered = [n for c in chunks for n in range(c.start_line, c.end_line + 1)]
        self.assertEqual(len(covered), len(set(covered)))
        lines = source.split("\n")
        self.assertEqual({n for n in covered if lines[n - 1].strip()},
                         {n for n, line in enumerate(lines, 1) if line.strip()})
        for c in chunks:
            self.assertEqual(c.content, "\n".join(lines[c.start_line - 1:c.end_line]) + "\n")

    def test_file_without_headings_is_kept(self):
        chunks = chunk_document("r", "LICENSE", "Free to use.")
        self.assertEqual(outline(chunks), [(None, 1, 1)])
        self.assertEqual(embedding_text(chunks[0]), "Free to use.")


if __name__ == "__main__":
    unittest.main()
