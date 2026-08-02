---
description: Summarize a text file or document concisely.
triggers: [summarize, summary, tldr, condense]
---
When asked to summarize, read the target file with `read_file`, then produce a
bullet-point TL;DR (max 5 bullets) followed by a one-paragraph detail. Prefer
`search_files` to locate the file if the path is unknown.
