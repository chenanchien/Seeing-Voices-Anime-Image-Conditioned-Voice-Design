M2 V7 full-test audio evaluation

1. Upload M2_V7_Full_Test_Colab.zip to the root of Google Drive / My Drive.
2. Open M2_V7_Full_Test_Colab.ipynb in Colab and select a GPU runtime.
3. Run all cells. Qwen Base and WavLM weights download automatically at pinned revisions.
4. Results save to MyDrive/M2_V7_Full_Test_Results. Rerun unchanged settings to resume.
5. The final cell saves/downloads a complete results ZIP.

255 test characters x 5 prompts = 1275 WAVs. One fixed image-predicted speaker vector per character (K=1).
No ground-truth vector conditions Qwen. No target norm calibration. Native 2048-D Qwen conditioning checked.
Primary metrics follow the existing M1 evaluator: normalize the mean of five unit generated WavLM embeddings,
then compare to each character's normalized mean of valid real WavLM clip embeddings.
Top-1/5 are retrieval hit percentages with the full 255-character gallery, pessimistic exact ties.
Additional outputs: mean-prompt SECS, per-character/clip CSV, prompt-pair stability, seen/unseen metrics.
Best-of-k is NOT evaluated. Validation gate is still false. Test results must not guide further model selection.
Cached real WavLM archives lack original model revision/preprocessing metadata; defaults are assumed.
This package cannot establish comparability with another paper table unless its evaluation protocol matches.
Qwen/WavLM weights are not bundled; network and several GB storage are needed on Colab.
The frozen checkpoint and test image inputs are included for audit; the runner uses frozen CPU predictions.
