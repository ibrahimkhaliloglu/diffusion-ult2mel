# Diffusion ult2mel

Predict **speech spectrograms from ultrasound videos of the tongue** with a **generative** model.

While a person speaks, an ultrasound probe under the chin films the tongue at about 81.5 frames per second.
This repository trains a network that looks at those tongue images and generates what the speech sounded like, as
a **mel spectrogram** (one mel frame per ultrasound frame). A vocoder such as HiFi-GAN can then turn the mel
spectrogram into audio. This is the core of a *silent speech interface*.

Regression models (like a plain 3D CNN or SlowFast) predict the *average* of all spectrograms that fit the tongue
images, which is blurred: harmonics and fine detail are washed out, and the vocoded speech sounds buzzy. Here a
**3D CNN** first makes such an estimate, and a **U-Net generator** trained with **flow matching** (a form of
diffusion) adds the missing detail. Both parts are trained together, **one model per speaker**.

Everything uses the public **TaL80** corpus, and **pretrained models for four speakers are included**, so you can
get predictions without training anything. Data, split and file formats are the same as in
[slowfast_ult2mel](../slowfast_ult2mel).

![Original, encoder estimate and generated mel spectrogram](docs/example_01fi_004_xaud.png)
*Test utterance `004_xaud` of speaker `01fi`. Top: mel spectrogram of the real audio. Middle: the 3D CNN's own
estimate μ (what a regression model gives). Bottom: generated from ultrasound only by `pretrained/01fi.pt`.*

---

## Contents

1. [What is in this repository](#1-what-is-in-this-repository)
2. [Step 1: Install](#2-step-1-install)
3. [Step 2: Get the data](#3-step-2-get-the-data)
4. [Step 3: Use our pretrained models](#4-step-3-use-our-pretrained-models)
5. [Step 4: Train your own model](#5-step-4-train-your-own-model)
6. [How the model works](#6-how-the-model-works)
7. [Sampling settings](#7-sampling-settings)
8. [Data details](#8-data-details)
9. [Results](#9-results)
10. [From mel spectrogram to audio](#10-from-mel-spectrogram-to-audio)
11. [Troubleshooting](#11-troubleshooting)
12. [References](#12-references)

---

## 1. What is in this repository

```
diffusion-ult2mel/
├── README.md               ← you are here
├── requirements.txt        ← Python packages to install
├── config.yml              ← every setting (data, model, training, sampling) in one file
│
├── download_data.py        ← Step 2: download the preprocessed data (easy way)
├── prepare_data.py         ← Step 2: or build it yourself from the raw corpus
├── predict.py              ← Step 3: generate mel spectrograms with a model
├── evaluate.py             ← Step 3: score a model on the test set
├── train.py                ← Step 4: train a new model
│
├── pretrained/             ← our trained models, one per speaker (45 MB each)
│   ├── 01fi.pt   02fe.pt   03mn.pt   04me.pt
│
├── scripts/
│   └── convert_checkpoint.py   ← how pretrained/ was made from the original research checkpoints
│
└── ult2mel/                ← the code the scripts use
    ├── preprocess.py       ← raw ultrasound + audio → aligned frames
    ├── data.py             ← train/validation/test split and chunks of frames
    ├── encoder.py          ← the 3D CNN encoder
    ├── unet.py             ← the 1D U-Net generator network
    ├── model.py            ← both together: training loss and sampling
    ├── training.py         ← weight averaging (EMA) and validation
    └── inference.py        ← whole-utterance prediction and the test scores
```

The whole workflow:

```mermaid
flowchart LR
    A["TaL80 corpus<br/>(ultrasound + audio)"] -->|"download_data.py<br/>or prepare_data.py"| B["data/h5/{speaker}.h5<br/>aligned frames"]
    B -->|train.py| C["runs/.../best.pt<br/>your model"]
    P["pretrained/{speaker}.pt<br/>our model"] --> D
    C --> D["predict.py"]
    B --> D
    D --> E["predictions/*.npy<br/>mel spectrograms + plots"]
    E -.->|"vocoder (optional)"| F["audio"]
```

---

## 2. Step 1: Install

You need **Python 3.10 or newer** and about **2 GB** of disk space (plus 300 MB per speaker of data).
A GPU (NVIDIA, CUDA) is strongly recommended for training; predicting works on a CPU, just more slowly
(a few seconds per utterance).

```bash
# 1. Get the code
git clone <this repository's URL> diffusion-ult2mel
cd diffusion-ult2mel

# 2. Create a separate Python environment so nothing clashes with your other projects
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the packages
pip install --upgrade pip
pip install -r requirements.txt
```

Check that it worked:

```bash
python -c "import torch; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
```

> **GPU not detected?** `pip install torch` sometimes installs the CPU-only build. Pick the command for your
> system at <https://pytorch.org/get-started/locally/>, run it, and check again.

Every command below is run from the `diffusion-ult2mel` folder with the environment active
(`source .venv/bin/activate`).

---

## 3. Step 2: Get the data

The [TaL80 corpus](https://ultrasuite.github.io/data/tal_corpus/) has synchronised tongue ultrasound and audio
of 81 speakers. We use four speakers: **`01fi`, `02fe`, `03mn`, `04me`**. Choose **one** of the two options.
(If you already have `data/h5/` from slowfast_ult2mel, copy or link it: the files are the same.)

### Option A (recommended): download the preprocessed files

We host the four speakers, already preprocessed, on
[Hugging Face](https://huggingface.co/datasets/ibrahimkhaliloglu/TaL80-UTI-mel-hdf5):

```bash
python download_data.py                    # all four speakers (about 1.2 GB)
python download_data.py --speakers 01fi    # or only one speaker (about 300 MB)
```

The files land in `data/h5/`, e.g. `data/h5/01fi.h5`. Done, go to [Step 3](#4-step-3-use-our-pretrained-models).

### Option B: build the files from the raw corpus

Download the raw recordings of a speaker with `rsync`
([official download instructions](https://ultrasuite.github.io/data/tal_corpus/#download)):

```bash
mkdir -p data/TaL80/core
cd data/TaL80/core
rsync -av ultrasuite-rsync.inf.ed.ac.uk::tal-corpus/TaL80/core/01fi .
cd ../../..
```

Then convert it (takes a few minutes per speaker):

```bash
python prepare_data.py --speakers 01fi
```

This writes `data/h5/01fi.h5`, identical to the file from Option A. What it does is described in
[Data details](#8-data-details).

---

## 4. Step 3: Use our pretrained models

The models in `pretrained/` were trained with exactly the settings in `config.yml`, one per speaker.
A model only works on **the speaker it was trained on**.

**See which test utterances exist** (sessions `004`–`013` were never used for training):

```bash
python predict.py --speaker 01fi --list
```
```
Test utterances of 01fi:
  004_xaud       591 frames
  005_xaud       482 frames
  ...
```

**Generate one utterance and save a picture:**

```bash
python predict.py --speaker 01fi --utterance 004_xaud --plot
```

This creates, in `predictions/`:

| File | What it is |
|---|---|
| `01fi_004_xaud_pred.npy` | generated log-mel spectrogram, shape `(frames, 80)` |
| `01fi_004_xaud_mu.npy` | the 3D CNN's own estimate μ (regression only), same shape |
| `01fi_004_xaud_gt.npy` | log-mel spectrogram of the real audio, same shape (for comparison) |
| `01fi_004_xaud.png` | all three, like the picture at the top of this page |

Load them in Python with `numpy.load("predictions/01fi_004_xaud_pred.npy")`.

The model is **generative**: it starts from random noise, so each run with a different `--seed` gives a slightly
different, equally plausible spectrogram. The same seed always gives the same result.

```bash
python predict.py --speaker 01fi --utterance 004_xaud --samples 3     # three samples: _pred, _pred_s1, _pred_s2
python predict.py --speaker 01fi --all                                # every test utterance
```

**Check the model's scores** (should match the [Results](#9-results) table):

```bash
python evaluate.py --speaker 01fi
```
```
model: pretrained/01fi.pt | sampling: 10 steps, temperature 0.5, guidance 2.0 | 3 samples per utterance
test MSE (generated): 0.4222   (standardised mel, 4983 frames)
test MSE (encoder μ): 0.3532
test GV:              0.947
```

---

## 5. Step 4: Train your own model

```bash
python train.py --speaker 01fi
```

What happens:

1. The speaker's utterances are split into **train / validation / test** ([details](#8-data-details)).
2. The network trains on random chunks of 128 frames (1.6 s), for up to 8,000 steps. Every 250 steps it is
   scored on the validation set. The best model so far is saved as `runs/cnn3d_unet_01fi_<date>/best.pt`.
3. Training **stops by itself** when the validation loss has not improved for 8 validations (2,000 steps).
4. The best model is scored on the test set.

```
utterances: 153 train, 18 validation, 10 test
model: 3D CNN + U-Net, 11,243,653 parameters (encoder 3,425,845, U-Net 7,817,808), device: cuda
step   250 | train loss 2.6053 | val flow 1.8921 | val μ MSE 0.9815 | val MSE 1.2449 | val GV 0.41 | lr 1.0e-04  <- saved best.pt
step   500 | ...
...
test MSE (generated):      0.42   (standardised mel, sessions 004-013, 3 samples per utterance)
```

The model is selected on **val flow**, the flow-matching loss on validation chunks with fixed noise: it measures how
well the generator models real spectrograms, not how close one sample is to the recording.
**val μ MSE** is the 3D CNN's own error, **val MSE** and **val GV** those of one generated sample.
The first validations look bad on purpose: validation uses an *average* of the weights over the last ~1,000 steps
(EMA), which still contains the random starting weights.

On one NVIDIA A100 a step takes about 0.3 s, so a full run is about 45 minutes. On a CPU it is many hours;
try `python train.py --speaker 01fi --max-steps 300` first to see the speed.

**Use your model** exactly like a pretrained one, by passing `--checkpoint`:

```bash
python predict.py  --speaker 01fi --utterance 004_xaud --plot --checkpoint runs/cnn3d_unet_01fi_<date>/best.pt
python evaluate.py --speaker 01fi --checkpoint runs/cnn3d_unet_01fi_<date>/best.pt
```

`runs/cnn3d_unet_01fi_<date>/log.csv` has the train and validation losses of every validation.

**Change settings** in `config.yml` (window length, U-Net size, learning rate, ...). Each line has a comment.
Results differ a little between runs because of random initialisation, random chunks and GPU arithmetic.

---

## 6. How the model works

### The idea

The tongue images do not fully determine the sound: voicing, pitch and fine spectral detail are only partly
visible. A regression model, trained with mean squared error, therefore predicts the **average** of all
spectrograms that fit, which is smooth and loses harmonics (see the middle panel of the figure at the top).

A **generative** model instead learns the whole *distribution* of spectrograms that fit the images and draws one
sample from it, which has realistic detail. We split the job into two parts that are trained together:

| | **Encoder: 3D CNN** | **Generator: 1D U-Net** |
|---|---|---|
| Sees | a 25-frame ultrasound window around every frame | the encoder's output for a whole chunk of frames |
| Produces | a mel estimate μ (80 per frame) and features h (500 per frame) | the residual mel − μ, starting from noise |
| Trained with | mean squared error of μ | flow matching |
| Size | 3.43 M parameters | 7.82 M parameters |

The final output is **mel = μ + generated residual**.

```mermaid
flowchart LR
    U["ultrasound chunk<br/>(T + 24) × 64 × 128"] --> E["3D CNN encoder<br/>(one 25-frame window per frame)"]
    E --> MU["μ: 80 × T<br/>mel estimate"]
    E --> H["h: 500 × T<br/>features"]
    MU --> C["condition<br/>580 × T"]
    H --> C
    N["noise × temperature<br/>80 × T"] --> G["U-Net, 10 Euler steps<br/>(flow matching)"]
    C --> G
    G --> R["residual 80 × T"]
    R --> PLUS(("+"))
    MU --> PLUS
    PLUS --> OUT["mel: 80 × T"]
```

### The encoder: a 3D CNN

The encoder is the 3D CNN of [Tóth & Shandiz (2021)](https://arxiv.org/abs/2104.11532). To describe frame *t*, it
looks at **25 ultrasound frames** centred on *t* (12 before, 12 after, ±150 ms), each resized to 64 scan lines × 128
pixels:

```mermaid
flowchart TB
    IN["25 ultrasound frames<br/>25 × 64 × 128, pixels scaled to −1 … 1"]
    IN --> C1["Conv3d 30, kernel 5×13×13, stride 5×2×2<br/>→ 5 × 32 × 64 (25 frames become 5 groups of 5)"]
    C1 --> C2["Conv3d 60, 1×13×13, stride 1×2×2 → 5 × 16 × 32<br/>max-pool 1×2×2 → 5 × 8 × 16"]
    C2 --> C3["Conv3d 90, 1×13×13, stride 1×2×1 → 5 × 4 × 16"]
    C3 --> C4["Conv3d 85, 1×13×13, stride 1×2×2 → 5 × 2 × 8<br/>max-pool 1×2×2 → 5 × 1 × 4"]
    C4 --> FL["flatten: 85 × 5 × 1 × 4 = 1,700"]
    FL --> FC["Dense 500 + Swish + Dropout = h"]
    FC --> MO["Dense 80 = μ"]
```

Every conv is followed by Swish and channel dropout (`Dropout3d`, 30 %). Only the first conv looks across time.

**Shared computation.** In a chunk, every frame needs its own 25-frame window, and neighbouring windows overlap
almost completely. Because the first conv's time kernel equals its time stride (5), a window is simply 5
independent groups of 5 frames. The encoder computes every group once, over the whole chunk, and each window
gathers its 5 groups (`ult2mel/encoder.py`). The result is identical to running the CNN window by window,
about 25 times cheaper.

### The generator: a 1D U-Net

The generator works on the whole chunk at once, along time, with the 80 mel bands as channels (as in the
Grad-TTS and Matcha-TTS decoders):

```mermaid
flowchart TB
    IN["x_t: 80 × T (noisy residual)  ⊕  condition [μ, h]: 580 × T"] --> CI["Conv1d → 128 × T"]
    CI --> D1["2 ResBlocks, 128 ch, T"] --> DS1["↓2"] --> D2["2 ResBlocks, 256 ch, T/2"] --> DS2["↓2"] --> D3["2 ResBlocks, 256 ch, T/4"]
    D3 --> M["ResBlock · self-attention over time · ResBlock"]
    M --> U3["⊕ skip, 2 ResBlocks, 256 ch, T/4"] --> US2["↑2"] --> U2["⊕ skip, 2 ResBlocks, 256 ch, T/2"] --> US1["↑2"] --> U1["⊕ skip, 2 ResBlocks, 128 ch, T"]
    U1 --> CO["Conv1d → velocity: 80 × T"]
    T["flow time t"] -.->|"sinusoidal embedding → MLP → FiLM in every ResBlock"| D1
```

A ResBlock is GroupNorm → Swish → Conv1d → GroupNorm → *scale and shift by the flow time* (FiLM) → Swish →
Dropout → Conv1d, plus a skip connection. The output conv starts at zero, so an untrained generator adds nothing
to μ. The self-attention at the bottom (T/4 resolution) lets every frame see the whole chunk.

### Flow matching

Flow matching ([Lipman et al., 2023](https://arxiv.org/abs/2210.02747); as in Matcha-TTS) learns to turn noise into
data along straight lines. With the residual y = mel − μ, noise x₀ ~ N(0, I) and a random time t between 0 and 1:

- the training input is the point **x_t = (1 − (1 − σ) t) · x₀ + t · y** on the line from noise to data
  (σ = 10⁻⁴), and
- the U-Net learns the **velocity y − (1 − σ) · x₀**, the direction from that point to the data.

To generate, start from noise at t = 0 and take 10 small steps along the predicted velocity (Euler method) to
t = 1. The result is the residual, which is added to μ.

### Training

The loss is **MSE(μ, mel) + flow-matching loss**. The gradient of the flow-matching loss also reaches the encoder
(μ is not detached), so the encoder learns features that are useful to the generator, not only a good average
(joint training, as in Grad-TTS).

| Setting | Value | Why |
|---|---|---|
| Training examples | random chunks of 128 frames (1.6 s), longer utterances drawn more often | the U-Net needs context, the chunk keeps memory low |
| Optimiser | AdamW, learning rate 2e-4, weight decay 0.01 | |
| Learning rate schedule | linear warm-up for 500 steps, then cosine decay to 10 % at step 8,000 | |
| Batch size | 32 chunks | |
| Gradient clipping | norm 1.0 | stabilises the first steps |
| Precision | bfloat16 on GPU (sampling in float32) | faster, same accuracy |
| Condition dropout | 10 %: the whole condition [μ, h] is replaced by zeros | trains an unconditional generator too, for classifier-free guidance |
| Weight averaging (EMA) | decay 0.999, used for validation and the saved model | |
| Model selection | lowest validation flow-matching loss (fixed noise), every 250 steps | |
| Early stopping | after 8 validations without improvement | one speaker (60k frames) overfits after a few thousand steps |

Size: **11.24 million parameters** (encoder 3.43 M, U-Net 7.82 M).

### Input and output scaling

- Ultrasound pixels (0–255) are scaled to the range −1 … 1 inside the model.
- The model works on **standardised** mel frames (each of the 80 bands has mean 0, standard deviation 1 over the
  training data). The training mean and standard deviation are saved inside the model file, and
  `predict.py` converts the output back to ordinary log-mel values.

### Window size

`n_frames` in `config.yml` sets the encoder's window. It must be **odd** and a **multiple of 5** (the first conv
reads groups of 5 frames): 15, 25, 35, 45, … The window is always centred on the target frame.

---

## 7. Sampling settings

Three numbers control how a spectrogram is generated. Their defaults are stored in the model file (from
`config.yml`) and can be changed for `predict.py` and `evaluate.py` without retraining:

| Option | Default | What it does |
|---|---|---|
| `--steps` | 10 | Euler steps from noise to mel. More steps follow the learned flow more precisely but take longer; 10 is enough for a near-straight flow. |
| `--temperature` | 0.5 | Scale of the starting noise. **0**: no randomness, every run gives the same spectrogram. **1**: full sampling, the most varied and detailed. In between: a compromise. |
| `--guidance` | 2.0 | Classifier-free guidance: the U-Net's prediction with the condition is pushed away from its prediction without it, by this factor. **1**: off. Higher values follow the ultrasound more strongly, at the cost of some naturalness. |

```bash
python predict.py  --speaker 01fi --utterance 004_xaud --plot --temperature 0          # deterministic
python evaluate.py --speaker 01fi --temperature 1.0 --guidance 1.0                     # plain sampling
```

The published results use the defaults (10 steps, temperature 0.5, guidance 2.0).

---

## 8. Data details

Identical to slowfast_ult2mel.

**Which recordings.** Only TaL80 recordings whose name ends in `aud`, `xaud` or `spo` (read and spontaneous speech
with audio) are used.

**Preprocessing** (`ult2mel/preprocess.py`, run by `prepare_data.py`):

1. Read the raw ultrasound (64 scan lines × 842 pixels per frame) and the frame rate and start time from the
   `.param` file.
2. The audio recording starts before the ultrasound: cut the audio so both start at the first ultrasound frame.
3. Resize every ultrasound frame to 64 × 128 (bicubic).
4. Compute an 80-band log-mel spectrogram (22,050 Hz, FFT 1024, 0–8,000 Hz, the same settings as HiFi-GAN) with
   a hop of `int(22050 / frame rate)` samples (270 at 81.5 fps), so there is **exactly one mel frame per
   ultrasound frame**.
5. Store all utterances of the speaker in one HDF5 file:

| Dataset in `{speaker}.h5` | Shape | Type | Content |
|---|---|---|---|
| `ult` | (N, 64, 128) | uint8 | ultrasound frames of all utterances, one after another |
| `mel` | (N, 80) | float32 | log-mel frame for each ultrasound frame |
| `boundaries` | (R, 2) | int64 | first and end frame of each utterance |
| `filenames` | (R,) | string | utterance names, e.g. `004_xaud` |

**Split** (`ult2mel/data.py`). Whole utterances are assigned to one set, never cut in pieces:

- **Test:** sessions `004` to `013` (e.g. `004_xaud`), about 10 utterances per speaker.
- **Validation:** 10 % of the remaining utterances, chosen by a shuffle with a fixed seed (17).
- **Train:** the rest.

**Chunks.** Training and validation use chunks of 128 consecutive frames from one utterance, plus 12 ultrasound
frames on each side for the windows. Validation uses a fixed grid of chunks over every validation utterance.
Prediction runs over a whole utterance in one pass. Past the start or end of an utterance, its first or last
ultrasound frame is repeated.

---

## 9. Results

Test scores of the models in `pretrained/` (standardised mel, sessions 004–013, frames with a full 25-frame
window, 3 samples per utterance with the default sampling settings; reproduce with `python evaluate.py --speaker <id>`):

| Speaker | MSE (generated) | MSE (encoder μ) | GV |
|---|---:|---:|---:|
| `01fi` | 0.422 | 0.353 | 0.947 |
| `02fe` | 0.501 | 0.410 | 0.901 |
| `03mn` | 0.383 | 0.304 | 0.994 |
| `04me` | 0.370 | 0.321 | 0.880 |

**How to read this.** MSE rewards the average, so a generated sample, which adds detail that is plausible but not
exactly the recording's, has a higher MSE than the encoder's smooth estimate μ. That is expected and is not the
point of the model. **GV** (global variance: how much each band varies over time, relative to the real mel) shows
what the generator adds: regression models stay around 0.6–0.8, the generated mels reach 0.88–0.99 (1 = as varied as
real speech). `02fe` has fewer recordings than the other speakers.

**Audio.** Vocoded with HiFi-GAN and scored automatically, pooled over the four speakers' test sets (40
utterances). These scores come from our research code, not from this repository (see
[From mel spectrogram to audio](#10-from-mel-spectrogram-to-audio)):

| System | MSE | GV | UTMOS ↑ | WER % ↓ | CER % ↓ | PER % ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 3D CNN (Tóth & Shandiz, 2021), per speaker | 0.347 | 0.67 | 1.30 | 77.1 | 69.7 | 73.6 |
| SottoVoce Network 1 (Kimura et al., 2019), per speaker | 0.358 | 0.60 | 1.30 | 63.7 | 40.9 | 67.1 |
| **3D CNN + U-Net generator (this repository)** | 0.421 | **0.93** | **3.05** | 83.7 | 57.1 | **63.6** |

UTMOS predicts naturalness (1–5). WER and CER are from Whisper large-v3 (WER capped at 100 % per utterance),
PER from a wav2vec 2.0 phoneme recogniser. The generator **more than doubles predicted naturalness** (UTMOS
1.3 → 3.05; it is higher than the 3D CNN's on every one of the 40 test utterances) and has the lowest phone error
rate, but Whisper's word error rate is higher than SottoVoce's. For comparison, HiFi-GAN on the real mel
spectrograms (copy synthesis) scores UTMOS 3.78 and PER 7.0 %.

---

## 10. From mel spectrogram to audio

The generated mels use the same scale as [HiFi-GAN](https://github.com/jik876/hifi-gan) (22,050 Hz, 80 bands,
FFT 1024, 0–8,000 Hz, natural log). One difference: HiFi-GAN expects one mel frame per **256** audio samples, while
ours have one per **270** samples (one per ultrasound frame). Stretch the mel in time before vocoding, e.g.:

```python
import numpy as np
from scipy.interpolate import interp1d

mel = np.load("predictions/01fi_004_xaud_pred.npy")          # (frames, 80)
n_out = round(len(mel) * 270 / 256)
mel_256 = interp1d(np.arange(len(mel)), mel, axis=0)(np.linspace(0, len(mel) - 1, n_out))
# give mel_256.T (80, frames) to a pretrained HiFi-GAN generator (e.g. the VCTK V1 or LJ V1 model)
```

Vocoding is not part of this repository to keep it small.

---

## 11. Troubleshooting

| Problem | Solution |
|---|---|
| `data/h5/01fi.h5 not found` | Run `python download_data.py --speakers 01fi` (Step 2). |
| `ModuleNotFoundError` | Activate the environment (`source .venv/bin/activate`) and run `pip install -r requirements.txt`. Run scripts from the repository folder. |
| `need time_kernel == time_stride, n_frames a multiple of it, and n_frames odd` | `n_frames` must be 15, 25, 35, … ([window size](#window-size)). |
| `CUDA out of memory` | Lower `batch_size` in `config.yml` (e.g. 16) for training. For prediction, very long utterances go through in one pass; use `--device cpu`. |
| Training is extremely slow | You are probably on CPU: check `torch.cuda.is_available()` (Step 1). |
| `num_workers` errors on Windows/macOS | Set `num_workers: 0` in `config.yml`. |
| `'xxx' is not a test utterance` | Only sessions 004–013 can be predicted with `predict.py`; see `--list`. The others were used for training. |
| Two runs of `predict.py` give different spectrograms | Expected with different `--seed` values: the model samples. Use the same seed, or `--temperature 0`. |
| `rsync` connection refused | Some networks block port 873; use Option A, or try another network. |

---

## 12. References

- **3D CNN:** L. Tóth, A. H. Shandiz. *3D Convolutional Neural Networks for Ultrasound-Based Silent Speech
  Interfaces.* ICAISC 2020. [arXiv:2104.11532](https://arxiv.org/abs/2104.11532)
- **Flow matching:** Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative
  Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **Matcha-TTS:** S. Mehta, R. Tu, J. Beskow, É. Székely, G. E. Henter. *Matcha-TTS: A Fast TTS Architecture with
  Conditional Flow Matching.* ICASSP 2024. [arXiv:2309.03199](https://arxiv.org/abs/2309.03199)
- **Grad-TTS:** V. Popov, I. Vovk, V. Gogoryan, T. Sadekova, M. Kudinov. *Grad-TTS: A Diffusion Probabilistic Model
  for Text-to-Speech.* ICML 2021. [arXiv:2105.06337](https://arxiv.org/abs/2105.06337)
- **Classifier-free guidance:** J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop.
  [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- **SottoVoce:** N. Kimura, M. Kono, J. Rekimoto. *SottoVoce: An Ultrasound Imaging-Based Silent Speech
  Interaction Using Deep Neural Networks.* CHI 2019.
- **TaL corpus:** M. S. Ribeiro, J. Sanger, J.-X. X. Zhang, A. Eshky, A. Wrench, K. Richmond, S. Renals.
  *TaL: a synchronised multi-speaker corpus of ultrasound tongue imaging, audio, and lip videos.* IEEE SLT 2021.
  [PDF](https://ultrasuite.github.io/papers/tal_corpus_SLT2021.pdf)
- **HiFi-GAN:** J. Kong, J. Kim, J. Bae. *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity
  Speech Synthesis.* NeurIPS 2020.
