
# DeHate Annotation Quality Notes

## Segment Timestamp Exceptions

Three records require manual review.

| Video ID | Label | Segment | Issue |
|---|---|---|---|
| 0TkO7wkbaiRy | Explicit | (36, 36) | Zero-duration interval |
| 827bWc90SFVT | Explicit | (69, 0) | Reversed interval |
| YDxIVFKmDa6S | Implicit | (16, 16) | Zero-duration interval |

### Handling policy

1. Preserve original annotation values.
2. Do not infer or modify timestamps.
3. Exclude invalid intervals from segment-level evaluation.
4. Retain video-level labels for separate classification experiments.
5. Revisit these records if clarification becomes available from the dataset authors.
