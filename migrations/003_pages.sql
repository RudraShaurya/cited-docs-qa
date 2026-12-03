-- Full text of each page, so the agent can read a whole page around a cited
-- chunk. Chunks can't be stitched back together exactly: they overlap and
-- can cross page boundaries. DOCX files have no pages, so they get no rows.
CREATE TABLE IF NOT EXISTS pages (
    document_id uuid REFERENCES documents(id) ON DELETE CASCADE,
    page        int  NOT NULL,
    text        text NOT NULL,
    PRIMARY KEY (document_id, page)
);
