# Dataset

```
raw/            resume files (syn_XXX.txt / .pdf, real_XXX.pdf / .txt)
ground_truth/   one JSON per resume, same id, must fit src/schema.py
manifest.csv    id, source (synthetic | real), style, file, notes
```

## Synthetic set (50)

Made by `generate_synthetic.py` with a fixed seed. Each resume's ground truth is built first and then rendered as text, so the label and the resume always agree. There are 10 styles with 5 resumes each:

| Style | What makes it hard |
|---|---|
| clean | nothing. It's the control group |
| table | pipe tables. Columns separate the role from the company |
| two_column | a real 2-column PDF. pdfplumber merges both columns line by line |
| hinglish | Hinglish headers and descriptions ("se ... tak", "abhi tak") |
| odd_dates | Aug '21, 2021.06, 8/21, Jul18, Till Date, Now |
| missing_sections | no phone, no experience or no projects (ground truth uses null or []) |
| noisy | spaced-out headers, lines broken mid-sentence, bullets, page footers inside sections |
| percentage | marks as %. Ground truth `cgpa` is null (prompt rule 4) |
| dense_paragraph | the whole resume as one block of prose |
| traps | the objective names a company they never worked at, plus LinkedIn, hobbies and referees |

Regenerate with `python data/generate_synthetic.py`. Real rows in the manifest are kept.

## Adding real resumes (10–20)

1. **Anonymise first.** Replace the name, email and phone with fake but consistent values, and keep the format messy. Remove addresses, photos and anything else that identifies the person. Get consent from whoever owns the resume.
2. Save the file as `raw/real_001.pdf` (or `.txt`).
3. Write `ground_truth/real_001.json` by hand. Follow the same rules as the prompt:
   - dates in YYYY-MM, "Present" for ongoing work and null when no date is given
   - cgpa null if only a percentage is given
   - names, companies and skills copied exactly as written
4. Add a manifest row: `real_001,real,real,raw/real_001.pdf,any notes`
5. Run `python data/validate_dataset.py`. Fix any ground truth it flags.

If you draft a ground truth with an LLM to save time, check every field by hand. Use a different model from the one you're benchmarking, or the benchmark grades the model against its own answers.
