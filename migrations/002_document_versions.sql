-- Several editions of the same document can coexist. `family` links them
-- (e.g. "Minimum-wages"), `last_updated` is the edition date printed in the
-- document itself, and `is_current` marks the newest edition in each family
-- so ordinary retrieval never answers from a superseded edition.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS family text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS last_updated date;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS is_current boolean NOT NULL DEFAULT true;

UPDATE documents SET family = title WHERE family IS NULL;
ALTER TABLE documents ALTER COLUMN family SET NOT NULL;

CREATE INDEX IF NOT EXISTS documents_family_idx ON documents (family);
