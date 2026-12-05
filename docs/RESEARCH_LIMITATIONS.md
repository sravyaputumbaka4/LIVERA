# Current scope and reporting limitations

1. This phase handles recorded videos. Live capture/stream processing is future architecture, not implemented functionality.
2. Unlabelled videos cannot support supervised classification metrics. Do not assign labels by filename or model prediction.
3. ASR converts speech to text; it is not itself a harmful-content classifier.
4. Frame sampling and generic visual embeddings are feature preparation, not a validated visual moderation model.
5. Report only measured outputs and retain failed-file logs. Do not fabricate accuracy, precision, recall, F1, or claims of real-time performance.
