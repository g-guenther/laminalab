# LaminaLab

## 1. AI-Powered Basement Membrane Segmentation and Quantification

**Challenge:** Develop a proof of concept for the automated segmentation of basement membranes in electron micrographs of human lung tissue and their morphological analysis. Beyond segmentation, the project focuses on quantifying structural features: thickness, continuity, local interruptions and irregularities.

The goal is to develop an AI model that can:
1. Reliably detect basement membranes.
2. Segment them at pixel level.
3. Quantify their thickness and continuity.
4. Identify interruptions and structural irregularities.
5. Potentially discover previously unrecognised morphological patterns.
Central question: Can artificial intelligence learn not only to recognise basement membranes, but also to quantify their structural changes automatically and reveal new morphological patterns across different organs?

**Input:** Conventional transmission electron microscopy (TEM) images and three-dimensional serial block-face scanning electron microscopy (SBF-SEM) data of biological tissue, starting with human lung tissue.

**Expected output:** Automated segmentation of basement membranes and quantitative analysis of their thickness, continuity and morphological features, potentially revealing patterns that have not been recognised before.

## 2. Models
The following models are included.

[**Experiment03_best_unet.pth:**](model/Experiment03_best_unet.pth) Best model so far from Experiment 03.
- Best epoch according to checkpoint: 1
- Validation Dice: 0.4993413414307404
- Saved threshold: 0.9

[**Experiment03_Trainingsstand_Epoche3.pth:**](model/Experiment03_Trainingsstand_Epoche3.pth)
Last saved training status.
- Saved epoch: 2
- Contains the training status for possible continuation.

[**Experiment02_Fallback.pth:**](model/Experiment02_Fallback.pth) Tried-and-true initial model from Experiment 02, Epoch 28.

## Training
Training was performed with following features:
- 80 training patches
- 32 validation patches
- U-Net architecture and training parameters:
  see [LaminaLab_Experiment03.py](src/LaminaLab_Experiment03.py)
- Training was performed on the CPU and stopped after epoch 3.

## Training Preview

![training_preview_epoch_055](./output/Training_Previews/epoch_055/validation_contact_sheet.png)