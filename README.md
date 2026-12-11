# SafeShift · Reviewing vision-language model decisions

SafeShift is an undergraduate research project on industrial inspection images. A false-safe error occurs when a model labels a hazardous scene as normal. The project asks how a reviewer can find and examine those errors when review time is limited.

```mermaid
flowchart LR
    A[Inspection image] --> B[Vision-language model]
    B --> C[Validated prediction]
    C --> D[Retrospective error analysis]
    C --> E[Case review in SafeShift Studio]
    E --> F[Reviewer decision and audit history]
```

**Illustrative case.** Suppose a model marks a fictional scene as normal. A reviewer examines the evidence and records a hazardous reference label. The case contributes one false-safe error. Selecting the case for review and correcting its label are separate events.

This overview describes the engineering problem and review workflow. Research data, evaluation sets, thesis materials, experiment results and the implementation are held separately.
