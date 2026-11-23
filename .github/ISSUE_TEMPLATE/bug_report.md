---
name: Bug report
about: Something builds but behaves wrong, crashes, or produces bad output
labels: bug
---

**Machine**
Mac model, memory size, macOS version (for example: M4 Pro, 24 GB, macOS 15.6)

**What happened**

**What you expected**

**Reproducer**

```
# the command that failed and its full output
```

**Model file**
- `quant` value of the `.nnq` header (`q4` or `native`; `nomnom verify` prints it):
- Does `nomnom verify <file.nnq>` pass?

**Notes**
Prompt length, `--ctx`, commit (`git rev-parse HEAD`), anything else relevant.
