## SYRIAN PRIVATE UNIVERSITY

Faculty of Artificial Intelligence Engineering Artificial Intelligence Engineering and Data

Science

## BILINGUAL ARABIC–ENGLISH SPEECH-ACTIVATED COMMAND RECOGNITION SYSTEM

Graduation Project I (Part One) — Chapters One to Three

Submitted in partial fulfillment of the requirements for the degree of B.Sc. in Artificial Intelligence Engineering and Data Science

Prepared by Hanin Shahin Anas Abo Assaf

Supervised by

Prof. Majida Al Bakkour Eng. Wesam Al Souhli

November 2026


## TABLE OF CONTENTS


## GLOSSARY OF TERMS AND ABBREVIATIONS

| Abbreviation | Full term | Meaning |
| --- | --- | --- |
| ASR | Automatic Speech Recognition | Converts spoken language into a word sequence or text. |
| CNN | Convolutional Neural Network | Learns local patterns from time–frequency features. |
| CRNN | Convolutional Recurrent Neural Network | Combines convolutional and recurrent layers. |
| DS-CNN | Depthwise Separable Convolutional Neural | Compact CNN using depthwise and pointwise convolutions. |
|   | Network |   |
| FAR | False Acceptance Rate | Fraction of negative audio incorrectly accepted as a |
|   |   | command. |
| FFT | Fast Fourier Transform | Efficient computation of the discrete Fourier transform. |
| FRR | False Rejection Rate | Fraction of target commands rejected or missed. |
| GSC | Google Speech Commands | English limited-vocabulary speech-command dataset. |
| GRU | Gated Recurrent Unit | Recurrent unit for modelling temporal dependencies. |
| KWS | Keyword Spotting | Detection of predefined words or commands in audio. |
| KWT-1 | Keyword Transformer, Version 1 | Transformer-based keyword-spotting architecture. |
| Log-Mel | Logarithmic Mel filterbank | Log-compressed spectral energies on the Mel scale. |
| LSTM | Long Short-Term Memory | Recurrent unit designed to model longer dependencies. |
| MFCC | Mel-Frequency Cepstral Coefficients | Compact speech features derived from log Mel energies. |
| OOV | Out of Vocabulary | Speech containing no supported target command. |
| RMS | Root Mean Square | Signal-energy measure used in audio quality checks. |
| SAS | Speech-Activated System | System that maps recognized speech commands to |
|   |   | application actions. |
| SNR | Signal-to-Noise Ratio | Ratio of signal power to noise power. |
| STFT | Short-Time Fourier Transform | Time-frequency analysis using overlapping windows. |
| TTS | Text-to-Speech | Technology that generates speech audio from text. |
| WAV | Waveform Audio File Format | Audio file format used by the datasets. |


## LIST OF FIGURES

Select a figure preview to jump to its location in the report.


## CHAPTER ONE: INTRODUCTION

## 1.1 Introduction

Speech is a natural interface for interacting with computers and digital applications. A speech-activated command system allows a user to issue a short spoken instruction instead of relying exclusively on a keyboard, mouse, or touch interface. For a predefined command vocabulary, Keyword Spotting (KWS) detects whether an audio segment corresponds to one of the supported commands and can reject speech outside that set. Unlike general-purpose Automatic Speech Recognition (ASR), KWS does not aim to transcribe arbitrary sentences. [2, 3]

This project investigates a lightweight command-recognition system for Arabic and English. It combines the Arabic Speech Commands dataset with Google Speech Commands (GSC), compares language-specific models with a shared bilingual model, and emphasizes evaluation on speakers excluded from training. An accepted command label is mapped to a restricted application action. The system is not a translation system and is not intended to understand unrestricted speech. [1, 2]

## 1.2 Scientific Problem

The scientific problem is to determine whether lightweight KWS models can recognize predefined commands in Arabic and English while generalizing to speakers and acoustic conditions not observed during training. Performance may decline when the speaker, microphone, background noise, accent, or recording environment changes. The source datasets also differ in size, speaker diversity, recording conditions, and vocabulary, creating risks of class imbalance, domain mismatch, and negative transfer when combined. [1, 2]

Problem summary. The project examines reliable recognition of predefined Arabic and English commands from unseen speakers, while ensuring that unknown speech and silence are rejected rather than triggering unintended actions.

The central research question is: Do lightweight KWS models generalize to unseen speakers in Arabic and English, and to what extent do multilingual joint training and data augmentation improve that generalization? The answer must be established experimentally; no performance outcome is assumed in advance.

## 1.3 Project Aim and Objectives

The main aim is to design and evaluate a reproducible speech-activated command-recognition pipeline for a predefined Arabic–English vocabulary, with explicit rejection of unknown speech and silence.

The specific objectives are:

- 1. Establish Arabic-only and English-only baseline models using consistent preprocessing and documented data splits.

- 2. Compare DS-CNN and CRNN, with KWT-1 as an optional higher-capacity comparison.

3. Build a bilingual shared-label experiment using the 19 identified literal lexical matches while preserving language-specific labels.

- 4. Evaluate generalization with speaker-disjoint test data and, if feasible, a challenge set recorded from new speakers.

- 5. Investigate training-only augmentation and compare Log-Mel features with MFCCs.

6. Measure classification quality, false acceptance and rejection, and model efficiency without inventing unmeasured results.

7. Map accepted command labels to restricted application actions using validation-selected confidence thresholds and optional temporal checks.


## Objectives summary

| Objective area | Expected focus |
| --- | --- |
| Baseline modelling | Build separate Arabic and English baseline systems. |
| Model comparison | Compare compact architectures and acoustic features. |
| Bilingual evaluation | Test shared lexical labels and retain language-specific classes. |
| Robustness | Evaluate unseen speakers, noise, temporal shifts, unknown speech, and silence. |
| Application decision | Map accepted labels to allowlisted actions and measure efficiency. |

## 1.4 State of the Art

Research on small-footprint keyword spotting has explored convolutional architectures designed to reduce computational cost. Sainath and Parada demonstrated convolutional neural networks for limited-vocabulary recognition, while Zhang et al. introduced “Hello Edge,” focusing on keyword spotting under microcontroller constraints. These works motivate measuring recognition performance and resource requirements together. [3, 4]

The Keyword Transformer applies self-attention to keyword spotting and provides a transformer-based comparison with convolutional approaches. Published benchmark results motivate its inclusion as an optional comparison, but they do not guarantee the same ranking for Arabic commands or for this project’s implementation. [5]

The Arabic Speech Commands dataset provides a benchmark for Arabic small-footprint keyword spotting, while Google Speech Commands is a widely used English limited-vocabulary dataset. Their combination enables a bilingual investigation, but differences in corpus size and recording domain must be treated as experimental factors. Results should be reported separately by language before pooled scores are presented. [1, 2]

Mel-frequency representations are commonly used for compact speech models. Davis and Mermelstein established a foundational comparison of parametric representations including MFCCs. The proposed system uses 40-bin Log-Mel filterbanks as its primary representation and MFCCs as a secondary comparison. Training-only SpecAugment may be evaluated as an optional augmentation method. [6, 7]

The research gap is practical and comparative: the references establish useful architectures, feature methods, and datasets, but do not determine how these choices behave in a bilingual Arabic–English command system under speaker-disjoint evaluation. This project addresses that gap through a reproducible comparison of language balance, unknown/silence rejection, and efficiency.

## 1.5 Proposed Solution (Brief Overview)

The proposed solution consists of audio standardization, acoustic feature extraction, a KWS classifier, and a command-decision stage. Audio is converted to mono, resampled to 16 kHz when required, and padded or cropped to a one-second segment. The primary representation is a 40-bin Log-Mel filterbank; MFCCs are retained for a controlled comparison. The classifier predicts supported command labels and negative classes representing unknown speech and silence. A confidence threshold selected on validation data determines whether a command is accepted. Accepted labels are mapped to allowlisted application actions; rejected audio causes no action. [1, 2, 6]

Two bilingual operating designs may be evaluated: a language-conditioned mode in which Arabic or English is selected by the user/application, and a shared bilingual classifier using a unified label inventory. A shared-vocabulary experiment may be designed only after candidate correspondences have been checked against the translation table and representative recordings. Semantically related but phonetically different words are not merged as identical labels.

The detailed methodology and matching workflow are presented in Chapter Three.

## 1.6 Expected Research Contribution

The intended contribution is a controlled comparison of language-specific and bilingual KWS systems for a predefined Arabic–English vocabulary. The study documents label alignment, protects speaker-disjoint evaluation, compares compact architectures and feature representations, and examines the trade-off between recognition performance and inference cost. No numerical performance gain is claimed before experiments are completed.


## 1.7 Beneficiaries and Potential Use

Potential beneficiaries include researchers and students working on speech interfaces and developers of lightweight voice-controlled applications. The system may support simple predefined actions in desktop or embedded applications. Its scope is limited to the evaluated vocabulary and acoustic conditions; it should not be treated as a general-purpose speech recognizer or safety-critical controller without further validation.

## 1.8 Organization of the Report

Chapter One introduces the scientific problem, objectives, related work, and brief proposed solution. Chapter Two presents the theoretical foundations of audio signals, digitization, speech recognition, command recognition, and the relevant KWS concepts. Chapter Three describes the datasets, tools and technologies, and the proposed methodology from audio input to application output.


## CHAPTER TWO: THEORETICAL STUDY

## 2.1 Definition of the Audio Signal

An audio signal is a time-varying physical phenomenon that represents sound. When captured by a microphone, sound-pressure variations are converted into an electrical signal. In its continuous-time form, its amplitude varies continuously with time. In a digital system, the signal is represented by numerical samples measured at discrete time intervals.

## 2.2 Types of Audio Signals

Analog audio signal: a continuous-time signal whose amplitude varies continuously. It is the form produced by a microphone before analog-to-digital conversion.

Digital audio signal: a discrete sequence of numerical samples representing the amplitude of the original sound at specific time intervals.

Mono audio: audio represented by one channel. It is suitable for the standardized input used in this project.

Stereo audio: audio represented by two channels, commonly left and right. It may be converted to mono when a single-channel model input is required.

Speech signal: an audio signal generated by human speech. It contains linguistic information as well as speaker, accent, and environmental characteristics.

Non-speech audio: silence, environmental noise, or other sounds that do not contain a target spoken command. Such examples are important for rejection.

## 2.3 Stages of Converting an Audio Signal into Digital Form

- 1. Sound capture: a microphone converts sound-pressure variations into an electrical signal.

- 2. Anti-aliasing filtering: a low-pass filter limits frequency components before sampling to reduce aliasing.

- 3. Sampling: the continuous signal is measured at regular time intervals. The sampling rate specifies the number of samples per second.

- 4. Quantization: each sampled amplitude is mapped to one of a finite set of numerical levels.

- 5. Encoding and storage: quantized values are represented in binary form and stored in a digital audio format.

For this project, audio is standardized to mono, 16 kHz, and one-second duration. A one-second mono segment at 16 kHz contains 16,000 samples. Short files are padded and longer files are cropped according to a documented policy.

## 2.4 Definition of a Speech Recognition System

Automatic Speech Recognition (ASR) is a technology that processes spoken language and converts it into a sequence of words or text. General-purpose ASR systems may handle sentences and utterances that are not restricted to a small predefined vocabulary. Their purpose is to recover the linguistic content of speech. [2]

## 2.5 Definition of a Voice Command Recognition System

A voice command recognition system identifies whether an audio input corresponds to one of a predefined set of commands. In this project, Keyword Spotting (KWS) is the central formulation: an audio segment is classified as a supported command or as a negative class such as unknown speech or silence. An accepted command label is then mapped to a restricted application action. [2, 3]


## 2.6 Difference Between Speech Recognition and Voice Command Recognition

| Aspect | Speech recognition (ASR) | Voice command recognition (KWS) |
| --- | --- | --- |
| Main purpose | Convert speech into a word sequence or text. | Detect one command from a predefined set. |
| Vocabulary | May be broad or open-ended. | Limited and predefined. |
| Output | Transcription / text. | Command label or rejection. |
| Typical use | Dictation, transcription, voice typing. | Voice-controlled application actions. |
| Unknown input | May attempt to transcribe it. | Should reject it rather than trigger an action. |

The proposed project implements command recognition, not general ASR, translation, or natural-language understanding. This narrower scope makes compact models and explicit rejection decisions appropriate. [2, 3]

## 2.7 Stages of Voice Command Recognition

- 1. Audio acquisition: capture or load a speech segment from a microphone or dataset.

- 2. Audio validation: check file readability, duration, channel count, clipping, amplitude, and silence.

- 3. Pre-processing: convert to mono, resample to 16 kHz, and pad or crop to one second.

- 4. Feature extraction: transform the waveform into a time–frequency representation such as Log-Mel filterbank features or MFCCs.

- 5. Classification: apply a trained KWS model to estimate supported command and negative-class probabilities.

- 6. Decision and rejection: compare confidence with a threshold selected on validation data; reject unknown or low-confidence inputs.

- 7. Action mapping: map an accepted command label to an allowlisted application action.

- 8. Feedback and repetition: provide application feedback if required and process the next segment during continuous operation.

## 2.8 Audio Standardization and Time–Frequency Features

Standardizing sample rate, channel count, and duration makes input dimensions consistent across examples. The proposed preprocessing converts each file to mono, resamples it to 16 kHz when necessary, and pads or crops it to one second. Signal checks include duration, sample rate, channel count, peak amplitude, clipping, RMS energy, and abnormal silence. Files are excluded only according to predefined corruption criteria, and every exclusion is logged.

The Short-Time Fourier Transform (STFT) analyzes overlapping windows of the waveform to represent how spectral energy changes over time. A window function such as the Hann window reduces edge discontinuities. The resulting spectrum is passed through a Mel filterbank. A Log-Mel representation applies logarithmic compression to filterbank energies. The primary project configuration uses 40 Mel bins, a 25 ms analysis window, and a 10 ms hop at 16 kHz. [6]

MFCCs are derived from log Mel-filterbank energies using a cosine transform to produce a compact set of coefficients. Comparing MFCCs with Log-Mel features tests whether feature representation affects command recognition under the same data splits and model settings. [6]

## 2.9 Training Data Augmentation

Data augmentation creates altered training examples to expose a model to controlled variation. Relevant transformations include mixing background noise at defined signal-to-noise ratios, small temporal shifts, modest speed perturbation (for example 0.9× and 1.1×), and limited gain variation. Augmentation is applied to training data only; validation and test sets remain unchanged in the primary evaluation. SpecAugment applies masking operations to time and frequency regions of speech features and may be evaluated as an optional experiment. [7]


## 2.10 Neural Architectures for Small-Footprint KWS

## 2.10.1 Depthwise Separable Convolutional Neural Network (DS-CNN)

A convolutional neural network learns local patterns from time–frequency features. A depthwise separable convolution separates spatial filtering from channel combination: a depthwise convolution filters each input channel independently, and a pointwise convolution combines channels. This factorization can reduce parameter count and computational cost, making DS-CNN a relevant baseline for resource-constrained keyword spotting. Actual size and speed depend on the selected architecture and must be measured. [4]

## 2.10.2 Convolutional Recurrent Neural Network (CRNN)

A CRNN combines convolutional layers with a recurrent layer. The convolutional part learns local time–frequency patterns, while a recurrent unit such as a GRU or LSTM models temporal dependencies across frames. A bidirectional recurrent layer can use the full one-second segment in offline classification; a causal or unidirectional design is more appropriate when streaming latency is central.

## 2.10.3 Keyword Transformer (KWT-1)

A Transformer uses self-attention to model relationships between input positions. In keyword spotting, a compact Keyword Transformer can operate on patches or embeddings derived from time–frequency features and use attention to combine information across frames. KWT-1 is an optional higher-capacity comparison when computational resources permit. Its suitability for a target device must be determined by measured model size, memory use, and inference latency. [5]

## 2.11 Bilingual Labels and Dataset Characteristics

The Arabic dataset description reports 40 Modern Standard Arabic command classes and 30 speakers. In the supplied executed EDA, the split CSVs contain 12,000 rows: 7,200 training, 2,400 validation, and 2,400 test clips. Filename-based speaker checks found 18, 6, and 6 speakers respectively, with zero overlap between splits. The inventory found 12,008 audio files, so eight files remain outside the listed split rows and require reconciliation. [1, 9]

The official Google Speech Commands v0.02 release is commonly described as having 35 command words, whereas v0.01 has 30. These published release descriptions do not confirm which revision is present in the selected neehakurelli Kaggle copy. The newer EDA notebook points to that exact source but has not been executed; its version, file count, class inventory, and split lists remain unverified. A separate executed audit of a different Kaggle copy reported 105,835 files and 35 class folders, but those figures must not be transferred to the selected source. [2, 8]

The EDA notebook treats the intersection of English folder labels as candidate mappings only, not as confirmed bilingual lexical equivalence. The Arabic dataset package may use English directory names as labels for Arabic recordings. Matching folder names such as yes, up, or stop cannot by itself prove that the spoken Arabic recording is the same English word. The candidate list must be checked against the dataset translation table and representative audio recordings before any classes are merged. Semantic similarity (for example, Arabic enable/disable and English on/off) is also insufficient to establish phonetic equivalence. Until this manual verification is documented, the number of approved shared labels remains unconfirmed.

## 2.12 Unknown and Silence Rejection

The Arabic corpus does not contain explicit silence and unknown classes according to its dataset description. These classes should be constructed from background-noise segments and out-of-vocabulary words, including unused GSC words where appropriate. At inference time, a confidence threshold selected on validation data rejects predictions whose maximum class probability is too low. Temporal smoothing, consecutive-frame agreement, and a cooldown interval may reduce unstable or repeated activations.

## 2.13 Generalization and Experimental Validity

Speaker identity, accent, microphone, background noise, speaking rate, and recording environment can affect speech signals. If recordings from the same speaker appear in training and test sets, a model may benefit from speaker-specific characteristics and produce an overly optimistic test estimate. Speaker-disjoint splits must therefore be preserved. All model selection and threshold tuning use training and validation data only; the fixed test set remains untouched until final evaluation.


## 2.14 Evaluation Metrics

Accuracy is the proportion of evaluated examples classified correctly. Macro-F1 is the unweighted mean of class-level F1 scores and is useful when class frequencies differ. Precision measures the fraction of predictions for a class that are correct; recall measures the fraction of true examples of a class that are detected. A confusion matrix shows which classes are mistaken for one another. FAR measures how often negative examples are incorrectly accepted as commands, while FRR measures how often target commands are rejected or missed. Efficiency is evaluated using parameter count, model size, memory use, computational cost, and inference latency on a specified device.

## 2.15 Chapter Summary

This chapter introduced audio signals and their types, analog-to-digital conversion, the distinction between general speech recognition and predefined voice-command recognition, and the stages of command recognition. It also reviewed preprocessing, feature extraction, augmentation, compact neural architectures, bilingual dataset considerations, rejection mechanisms, generalization, and evaluation metrics. These concepts form the theoretical basis for Chapter Three.


COMPARATIVE REVIEW OF RELATED STUDIES

Reference Study

Input

Output

Dataset

Evaluation Metrics

Results

Positives

Negatives

Kucharski, Idzikowski &

One-second, 16 kHz

Keyword class label

Google Speech Commands

Precision, Recall,

>99% on both corpora; CRNN-L

Rigorous reproducibility:

One recording per word per

Sarnicka (2026)

mono WAV keyword

(35-word primary

v0.02 + WavReach extension:

F1-score, confusion

0.945/0.976; plain DNN drops 28 points

evaluation on freshly recorded,

speaker (empty

Benchmarking KWS on

utterances (ITU-T

vocabulary; implicit

3,710 recordings from 106

matrices.

on new speakers; Attention RNN

unseen speakers as a faithful

silence/unknown coverage);

## classes). COMPARATIVE REVIEW OF RELATED STUDIES non-native speakers (one recording per word per degrades to 78.45% on original GSC. generalization measure. silence/unknown speaker).

Google Speech Commands

P.800-compliant

apparent copy error in reporting.

with a New Data Extension —

recording).

Int. J. Electronics &

Telecommunications, 72(3)

|   | Reference Study Sukhadiya & Chowdhury |   | Input Raw 16 kHz speech |   | Output ASR, Arabic dialect ID |   | ≈4,001 h Arabic + 3,565 h Dataset | Evaluation Metrics WER (ASR); |   | HArnESS-L: WER 15.5% (MGB2), 41.6% Results |   | First family of Arabic SSL Positives |   | Frozen-encoder evaluation only Negatives |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   | (2026) |   | waveforms (Arabic |   | (ADI-5), and emotion |   | English pre-training from |   | classification accuracy | (MGB3); SER 94.66%; DID 84.98% — |   | foundation models trained from |   | (full fine-tuning may differ); |   |
| Kucharski, Idzikowski & | HArnESS: Lightweight | One-second, 16 kHz | dialect and English). | Keyword class label | recognition (KSU | Google Speech Commands | QASR, MGB3, LibriSpeech, | Precision, Recall, | (DID, SER). | outperforms HuBERT-L and XLS-R on all | >99% on both corpora; CRNN-L | scratch; principled | Rigorous reproducibility: | indirect comparisons; Figure 2 | One recording per word per |
| Sarnicka (2026) | Arabic SSL Foundation | mono WAV keyword |   | (35-word primary | Emotion). | v0.02 + WavReach extension: | CommonVoice, GigaSpeech, | F1-score, confusion |   | Arabic tasks; 79.4% compression costs | 0.945/0.976; plain DNN drops 28 points | accuracy–efficiency trade-off | evaluation on freshly recorded, | plots WER on an inverted axis. | speaker (empty |
| Benchmarking KWS on | Models via Iterative | utterances (ITU-T |   | vocabulary; implicit |   | 3,710 recordings from 106 | YouTube; evaluation on | matrices. |   | +4.7 WER, −14.4 DID points. | on new speakers; Attention RNN | study. | unseen speakers as a faithful |   | silence/unknown coverage); |
| Google Speech Commands | Distillation — | P.800-compliant |   | silence/unknown |   | non-native speakers (one | MGB2/MGB3, ADI-5, KSU |   |   |   | degrades to 78.45% on original GSC. |   | generalization measure. |   | apparent copy error in reporting. |
| with a New Data Extension — | SPEAKABLE@LREC 2026 | recording). |   | classes). |   | recording per word per | Emotion. |   |   |   |   |   |   |   |   |
| Int. J. Electronics & Gan & Li (2025) |   |   | Synthetic one-second |   | Command text (23 EN, speaker). 384,621 synthesized clips |   |   |   | Quality score Q; ASR | DS-CNN (EN) 99.46%; 97.18% (ZH); |   | Large-scale, quality-filtered |   | Train and test on same |   |
| Telecommunications, 72(3) SynTTS-Commands: |   |   | speech command |   | 25 ZH) paired with |   | (111.33 h) over 48 commands; |   | verification; parameter | CRNN 99.50% / 97.42%; INT8 |   | synthetic corpus; TTS |   | generator (no real-speech |   |
|   | Synthetic Speech Command |   | utterances (WAV, |   | speaker embeddings. |   | timbres from VoxCeleb1/2 and |   | efficiency; accuracy. | EfficientNet-B0 97.93%. |   | augmentation shown viable for |   | evaluation); no OOV negatives |   |
| Sukhadiya & Chowdhury | Dataset for TinyML Keyword | Raw 16 kHz speech | 35.76 GB). | ASR, Arabic dialect ID |   | ≈4,001 h Arabic + 3,565 h | speakers from FreeST | WER (ASR); |   |   | HArnESS-L: WER 15.5% (MGB2), 41.6% | tiny-footprint KWS training. | First family of Arabic SSL | or noise; English/Chinese only. | Frozen-encoder evaluation only |
| (2026) | Spotting — arXiv:2511.07821 | waveforms (Arabic |   | (ADI-5), and emotion |   | English pre-training from | Mandarin. | classification accuracy |   |   | (MGB3); SER 94.66%; DID 84.98% — |   | foundation models trained from |   | (full fine-tuning may differ); |
| HArnESS: Lightweight | Cohn et al. (2026) | dialect and English). | Read-aloud audio of 30 | recognition (KSU | ASR transcripts; | QASR, MGB3, LibriSpeech, | Virtual Assistant Session (VAS) | (DID, SER). | Word Error Rate | Mean WER = 0.32 (dementia) vs 0.12 | outperforms HuBERT-L and XLS-R on all | First systematic quantitative | scratch; principled | Read (non-spontaneous) | indirect comparisons; Figure 2 |
| Arabic SSL Foundation | Speech Recognition |   | Alexa-style commands | Emotion). | per-segment WER | CommonVoice, GigaSpeech, | subset of DementiaBank: 83 |   | (WER); linear | (controls), p<0.001; no significant | Arabic tasks; 79.4% compression costs | evidence of ASR inequity by | accuracy–efficiency trade-off | speech; conservative estimate; | plots WER on an inverted axis. |
| Models via Iterative Challenges for Older Adults |   |   | from older adults. |   | statistically linked to | YouTube; evaluation on | participants (30 cognitively |   | mixed-effects models; | normal–MCI gap (p=0.14); no worst IoT +4.7 WER, −14.4 DID points. |   | cognitive status; actionable | study. | US English only; MCI |   |
| Distillation — with Cognitive Impairment — |   |   |   |   | acoustic-prosodic | MGB2/MGB3, ADI-5, KSU normal, 8 MCI, 45 dementia). |   |   | AICc comparison; | commands; Whisper medium helps |   | accessibility recommendations. |   | classification based on MoCA |   |
| SPEAKABLE@LREC 2026 CHI 2026 |   |   |   |   | features. | Emotion. |   |   | MuMin; VIF | dementia group most. |   |   |   | score, not clinical diagnosis. |   |
|   |   |   |   |   |   |   |   |   | diagnostics. |   |   |   |   |   |   |
| Gan & Li (2025) |   | Synthetic one-second |   | Command text (23 EN, |   | 384,621 synthesized clips |   | Quality score Q; ASR |   |   | DS-CNN (EN) 99.46%; 97.18% (ZH); |   | Large-scale, quality-filtered |   | Train and test on same |
| SynTTS-Commands: | Abdoli et al. (2026) | speech command | Code-switched speech | 25 ZH) paired with | System rankings (ASR | (111.33 h) over 48 commands; | 1,200 professionally recorded | verification; parameter | WER (jiwer); | ElevenLabs Scribe v2 leads: 13.2% WER | CRNN 99.50% / 97.42%; INT8 | First benchmark addressing | synthetic corpus; TTS | Commercial conflict of interest; | generator (no real-speech |
| Synthetic Speech Command | Benchmarking Commercial | utterances (WAV, | recordings | speaker embeddings. | transcripts per API). | timbres from VoxCeleb1/2 and | clips (300 per pair): | efficiency; accuracy. | multilingual | / 0.936 BERTScore; OpenAI 38.6%, | EfficientNet-B0 97.93%. | Arabic/Persian code-switching; | augmentation shown viable for | scripted read-aloud speech; no | evaluation); no OOV negatives |
| Dataset for TinyML Keyword | ASR Systems on | 35.76 GB). | (intra-sentential |   |   | speakers from FreeST | Egyptian-English, |   | BERTScore; Kendall’s | Google 39.4%, Azure 43.6%; Deepgram |   | validates BERTScore as | tiny-footprint KWS training. | confidence intervals or | or noise; English/Chinese only. |
| Spotting — arXiv:2511.07821 | Code-Switched Speech — |   | language mixing). |   |   | Mandarin. | Saudi-English, Persian-English, |   | rank correlation. | 5.0% German-only. |   | semantically fairer metric. |   | significance tests; modest |   |
|   | arXiv:2605.19069 (PerlAI) |   |   |   |   |   | German-English; quiet |   |   |   |   |   |   | per-pair sample limit. |   |
|   |   |   |   |   |   |   | environment, headset/USB |   |   |   |   |   |   |   |   |
| Cohn et al. (2026) |   | Read-aloud audio of 30 |   | ASR transcripts; |   | Virtual Assistant Session (VAS) mics. |   | Word Error Rate |   |   | Mean WER = 0.32 (dementia) vs 0.12 |   | First systematic quantitative |   | Read (non-spontaneous) |
| Speech Recognition |   | Alexa-style commands |   | per-segment WER |   | subset of DementiaBank: 83 |   | (WER); linear |   |   | (controls), p<0.001; no significant |   | evidence of ASR inequity by |   | speech; conservative estimate; |
| Challenges for Older Adults Warlewski et al. (2026) from older adults. Streaming 16 kHz statistically linked to Keyword posteriors at participants (30 cognitively Google Speech Commands (10 mixed-effects models; Accuracy, F1-score, |   |   |   |   |   |   |   |   |   | SM-STMC-1s: 0.9382 accuracy / 0.9403 normal–MCI gap (p=0.14); no worst IoT Sustained streaming KWS with cognitive status; actionable Evaluated only on GSC task, not US English only; MCI |   |   |   |   |   |
| with Cognitive Impairment — | SM-STMC: Streaming |   | audio 40-bin log-Mel | acoustic-prosodic | each streaming step | normal, 8 MCI, 45 dementia). | commands + negative class) | AICc comparison; | MCPS, memory | F1 vs VGG1 0.9278/0.9292; on 2 s | commands; Whisper medium helps | state-of-the-art efficiency on | accessibility recommendations. | Arabic commands; headline | classification based on MoCA |
| CHI 2026 | Keyword Spotting with |   | spectrogram (window | features. | under real-time |   | and extended variant with 0.5 s | MuMin; VIF | footprint (bytes), | padded input VGG1 up to 0.9715 F1 vs | dementia group most. | MCU-class hardware; no |   | figures correspond to recall; | score, not clinical diagnosis. |
|   | Statically-Scheduled |   | 1024, hop 256); |   | constraints. |   | silence appended per side. | diagnostics. | latency. | 0.5798 (single-window VGG1); up to 82% |   | retraining required. |   | limited comparator set. |   |
|   | Short-Term Memory |   | utterances padded ±0.5 |   |   |   |   |   |   | MCPS and 65% memory reduction. |   |   |   |   |   |
|   | Convolutions — |   | s. |   |   |   |   |   |   |   |   |   |   |   |   |
| Abdoli et al. (2026) arXiv:2609.35005 |   | Code-switched speech |   | System rankings (ASR |   | 1,200 professionally recorded |   | WER (jiwer); |   |   | ElevenLabs Scribe v2 leads: 13.2% WER |   | First benchmark addressing |   | Commercial conflict of interest; |
| Benchmarking Commercial |   | recordings |   | transcripts per API). |   | clips (300 per pair): |   | multilingual |   |   | / 0.936 BERTScore; OpenAI 38.6%, |   | Arabic/Persian code-switching; |   | scripted read-aloud speech; no |
| ASR Systems on |   | (intra-sentential |   |   |   | Egyptian-English, |   | BERTScore; Kendall’s |   |   | Google 39.4%, Azure 43.6%; Deepgram |   | validates BERTScore as |   | confidence intervals or |
| Code-Switched Speech — |   | language mixing). |   |   |   | Saudi-English, Persian-English, |   | rank correlation. |   |   | 5.0% German-only. |   | semantically fairer metric. |   | significance tests; modest |
| arXiv:2605.19069 (PerlAI) |   |   |   |   |   | German-English; quiet |   |   |   |   |   |   |   |   | per-pair sample limit. |
|   |   |   |   |   |   | environment, headset/USB |   |   |   |   |   |   |   |   |   |
|   |   |   |   |   |   | mics. |   |   |   |   |   |   |   |   |   |
| Warlewski et al. (2026) |   | Streaming 16 kHz |   | Keyword posteriors at |   | Google Speech Commands (10 |   | Accuracy, F1-score, |   |   | SM-STMC-1s: 0.9382 accuracy / 0.9403 |   | Sustained streaming KWS with |   | Evaluated only on GSC task, not |
| SM-STMC: Streaming |   | audio | 40-bin log-Mel | each streaming step |   | commands + negative class) |   | MCPS, memory |   |   | F1 vs VGG1 0.9278/0.9292; on 2 s |   | state-of-the-art efficiency on |   | Arabic commands; headline |
| Keyword Spotting with |   | spectrogram (window |   | under real-time |   | and extended variant with 0.5 s |   | footprint (bytes), |   |   | padded input VGG1 up to 0.9715 F1 vs |   | MCU-class hardware; no |   | figures correspond to recall; |
| Statically-Scheduled |   | 1024, hop 256); |   | constraints. |   | silence appended per side. |   | latency. |   |   | 0.5798 (single-window VGG1); up to 82% |   | retraining required. |   | limited comparator set. |
| Short-Term Memory |   | utterances padded ±0.5 |   |   |   |   |   |   |   |   | MCPS and 65% memory reduction. |   |   |   |   |
| Convolutions — |   | s. |   |   |   |   |   |   |   |   |   |   |   |   |   |

arXiv:2609.35005


## CHAPTER THREE: BILINGUAL ARABIC–ENGLISH SPEECH-ACTIVATED COMMAND RECOGNITION SYSTEM

## 3.1 Database Description

The project uses two principal datasets: Arabic Speech Commands from the specified Kaggle source (abdulkaderghandoura/arabic-speech-commands-dataset) and Google Speech Commands from the selected Kaggle source (neehakurelli/google-speech-commands). The executed EDA notebook found 12,008 audio files under the Arabic Kaggle root. The supplied train.csv, val.csv, and test.csv files contain 12,000 rows in total: 7,200 training, 2,400 validation, and 2,400 test examples. The dataset description reports 40 Modern Standard Arabic command classes and 30 speakers. The executed notebook inferred speaker identifiers from filenames and found 18, 6, and 6 speakers in the three respective splits, with zero speaker overlap between train, validation, and test. The eight additional discovered files are not represented in the 12,000 split rows and must be reconciled in the final manifest rather than silently assigned. [1, 9]

The Arabic dataset is distributed with train.csv, val.csv, and test.csv. The documented split is speaker-disjoint: 7,200 training clips from 18 speakers, 2,400 validation clips from 6 speakers, and 2,400 test clips from 6 speakers. This separation is important because it tests generalization to speakers excluded from training and validation. The dataset is stated to use the CC BY 4.0 licence. The filename convention includes an eight-digit speaker identifier and a two-digit repetition indicator; this metadata can support a split audit. [1]

The selected English source is the Kaggle dataset page specified for this project:

neehakurelli/google-speech-commands [8]. The latest supplied EDA notebook is configured to this exact source, but its cells contain no executed inventory output. Therefore, the exact revision, archive version, file count, class-folder inventory, and split-list counts for this selected copy cannot yet be confirmed from the supplied files. A separate earlier executed notebook inspected a different Kaggle copy, sylkaladin/speech-commands-v2, and reported 105,835 audio files, 35 command folders, 9,981 validation-list entries, and 11,005 testing-list entries. Those figures belong to that different copy only and must not be attributed to the selected neehakurelli source. The official Speech Commands v0.02 release is commonly described as having 35 command words; this is contextual reference information, not confirmation of the selected Kaggle archive [2, 8]. Rerun the EDA notebook against the selected source and record its Kaggle version/revision, archive checksum, class folders, split-list integrity, and background-noise contents before training.

| Characteristic | Arabic Speech Commands | Google Speech Commands (selected source; |
| --- | --- | --- |
|   |   | version pending) |
| Language | Modern Standard Arabic | English |
| Vocabulary | 40 Arabic command classes (dataset | Not confirmed for selected source |
|   | description) |   |
| Audio count | 12,008 files found; 12,000 CSV split rows | Not confirmed for selected source; rerun EDA |
| Speakers | 30 in dataset description; 18 / 6 / 6 in split audit | Not verified for selected Kaggle copy |
| Audio format | Dataset description: one-second mono WAV at | Selected archive format not yet confirmed by |
|   | 16 kHz | executed audit |
| Split | 7,200 / 2,400 / 2,400 CSV rows; speaker IDs | Selected source split lists not yet audited |
|   | disjoint in audit |   |
| Noise data | background-noise directory reported in dataset | Selected archive background-noise folder not yet |
|   | description | audited |
| Licence | CC BY 4.0 (as reported) | Confirm on selected Kaggle dataset card / archive |

*Table 3.1. Comparison of the two speech-command datasets.*

*Table 3.2. Arabic dataset split*

| Subset | Clips | Speakers | Clips per class |
| --- | --- | --- | --- |
| Training | 7,200 | 18 | 180 |
| Validation | 2,400 | 6 | 60 |
| Testing | 2,400 | 6 | 60 |


## 3.1.1 Shared Vocabulary and Label Alignment

The EDA notebook identifies a candidate intersection between the Arabic dataset class-folder labels and the English class folders. This intersection is not an approved shared vocabulary: the Arabic folders may use English labels for Arabic speech recordings. The project must inspect the dataset translation table and listen to representative recordings before deciding which labels are truly equivalent. Until that review is complete, retain language-specific labels and report the shared-label count as pending verification.

| Arabic dataset label / spoken item English folder label |   | Status |
| --- | --- | --- |
| Arabic digit recordings | zero–nine | Candidate only; verify |
| Arabic yes/no recordings | yes / no | Candidate only; verify |
| Arabic vertical-direction recordings | up / down | Candidate only; verify |
| Arabic horizontal-direction recordings | right / left | Candidate only; verify |
| Arabic forward/backward recordings | forward / backward | Candidate only; verify |
| Arabic stop recording | stop | Candidate only; verify |
| Arabic enable/disable recordings | on / off | Do not merge by meaning alone |
| Arabic start recording | go | Candidate only; verify audio |

*Table 3.3. Candidate label correspondences requiring linguistic and audio verification.*

## 3.1.2 Negative Classes and Data Governance

The Arabic dataset does not provide explicit silence and unknown classes. These should be constructed from background-noise segments and out-of-vocabulary words, including unused GSC words where appropriate. Negative examples must be diverse and must not accidentally contain target commands. The sampling policy and class balance must be defined before training. A dataset manifest should record file path, source dataset, speaker ID where available, language, original label, mapped label, duration, sample rate, channel count, split, and augmentation lineage. Dataset version, licence, download date, checksums, corrupted files, and exclusion reasons should be recorded.

Dataset audit status: The Arabic split CSVs and speaker separation were inspected in the executed notebook. The exact selected English Kaggle source is configured in the newer notebook, but that notebook has no execution results. The earlier executed English inventory used a different Kaggle publisher; its figures are not evidence for the selected source. The selected English archive version must therefore be confirmed by rerunning the notebook with the exact neehakurelli dataset attached.

## 3.2 Tools and Technologies

The supplied exploratory data-analysis notebooks use Python, NumPy, Pandas, Matplotlib, SoundFile, and Librosa for dataset inventory, split inspection, audio metadata checks, and exploratory visualization. The executed notebook uses a fixed random seed of 42 for reproducible sampling. These notebooks perform dataset auditing only: they do not train a recognition model or establish recognition-performance metrics. The newer notebook is configured to the exact selected Kaggle URLs; however, its output cells are not executed, so the English-source inventory remains pending.

| Tool / technology | Role in the project | Status in supplied project files |
| --- | --- | --- |
| Python | Main programming language for data processing and | Specified in the EDA notebook. |
|   | experiments. |   |
| Kaggle Notebook | Execution environment and access to selected Kaggle | Notebook paths and sources are |
|   | datasets. | configured for Kaggle. |
| NumPy and Pandas | Numerical operations, manifests, CSV handling, and | Used in the supplied EDA notebook. |
|   | dataset statistics. |   |
| Matplotlib | Exploratory charts and dataset visualizations. | Imported in the supplied EDA notebook. |
| SoundFile | Audio file reading and metadata inspection where | Optional import in the supplied EDA |
|   | available. | notebook. |
| Librosa | Audio decoding, resampling, and signal feature | Optional import in the supplied EDA |
|   | analysis. | notebook. |


| Tool / technology | Role in the project | Status in supplied project files |
| --- | --- | --- |
| Deep-learning framework | Implementation and training of DS-CNN, CRNN, and | Not specified in the supplied |
|   | optional KWT-1. | implementation materials; confirm before |
|   |   | final submission. |

Table 3.4. Tools and technologies identified in the supplied project files.

The exact deep-learning framework, version, optimizer, hardware, and deployment target are not identified in the supplied documents. These details must be added from the actual implementation rather than inferred. The exploratory notebook must not be described as a completed model-training environment.

## 3.3 Project Methodology

The methodology follows the complete path from audio input to application output. It is organized into sequential stages so that every stage has a defined input, operation, and output. The same preprocessing and evaluation policy is applied consistently across language-specific and bilingual experiments.

## 3.3.1 Dataset Acquisition and Audit

The two selected dataset archives are downloaded from their documented sources. The Arabic source is the Arabic Speech Commands GitHub repository and the English source is the project-selected Kaggle copy of Google Speech Commands. The exact GSC version is verified before experiments. An inventory script enumerates audio files, records archive details, checks class folders and split files, and computes checksums. The supplied EDA notebook is used to audit file counts, split rows, label balance, path resolution, speaker leakage, and audio metadata.

## 3.3.2 Split Preservation and Leakage Prevention

The published speaker-disjoint Arabic split is preserved. For GSC, the official validation and testing lists are retained when present. Individual clips are never randomly split if this allows the same speaker to appear across training and evaluation. The test set remains untouched until model selection and threshold tuning are complete. If speaker identity can be reliably established across source corpora, cross-corpus speaker leakage is prevented; anonymous GSC contributors are not identified.

## 3.3.3 Audio Validation and Pre-processing

Each file is checked for readability, duration, sample rate, channel count, peak amplitude, clipping, RMS energy, and abnormal silence. Audio is decoded consistently, converted to mono, resampled to 16,000 Hz if required, and padded or cropped to a one-second window (16,000 samples). Every resampling or cropping operation is recorded. Short clips use deterministic padding, and longer clips use a documented crop policy. Silence is not removed indiscriminately because it is relevant to negative-class detection and streaming operation.

## 3.3.4 Feature Extraction

The primary representation is a 40-bin Log-Mel filterbank. The initial reproducible configuration uses a 25 ms analysis window and 10 ms hop at 16 kHz, a Hann window, power spectrum, Mel filterbank, and logarithmic compression. The exact FFT size and feature implementation are fixed in the experiment configuration. MFCCs are evaluated as a secondary controlled feature comparison. [6]

## 3.3.5 Data Augmentation

Augmentation is applied only to training data. The planned transformations include mixing background noise at sampled signal-to-noise ratios, small temporal shifts, modest speed perturbation such as 0.9× and 1.1×, and optional gain variation. SpecAugment may be applied to feature tensors. Transformation ranges are selected through validation experiments and must preserve command identity. Validation and test data remain unaugmented in the primary evaluation. [7]


## 3.3.6 Model Training

Separate Arabic-only and English-only models are trained first to establish language-specific baselines. The planned model families are DS-CNN and CRNN; KWT-1 is included only if time and computational resources permit. A bilingual shared-label model is trained only after candidate correspondences have been manually validated; otherwise, language-specific labels are retained. An optional full-vocabulary bilingual experiment retains the Arabic labels and supported English labels as distinct classes. Single-label classification uses cross-entropy loss. Optimizer, learning rate, batch size, scheduler, weight decay, and epoch limit are selected using validation performance, with early stopping based on validation macro-F1 or another predeclared metric.

Because the English corpus is much larger than the Arabic corpus, the bilingual experiment compares natural sampling with balanced or temperature-based sampling by language/class; loss weighting may be evaluated as an optional condition. Random seeds, augmentation lineage, software versions, configurations, checkpoints, and logs are preserved.

## 3.3.7 Classification, Rejection, and Action Mapping

The acoustic KWS stage maps the feature sequence to a posterior distribution over supported command classes, including unknown and silence. The decision stage applies a confidence threshold selected on validation data and optional temporal smoothing or debounce logic. If the predicted class is negative or confidence is below the threshold, the input is rejected and no action is performed. Otherwise, the accepted class is mapped to a safe, allowlisted application action. This pipeline performs command classification; it is not translation or unrestricted speech transcription.

## 3.3.8 Bilingual Operating Modes

Language-conditioned mode: the user or application selects Arabic or English before recognition. This reduces ambiguity and uses the corresponding language-specific model or label set.

Shared bilingual mode: a single classifier predicts from a unified label inventory. Language-specific labels remain distinct except for the intentionally shared lexical labels. This mode is evaluated using only manually verified cross-language equivalents as shared labels.

## 3.3.9 Streaming Operation

For continuous operation, the system captures successive audio segments and repeats preprocessing, feature extraction, classification, and decision-making for each segment. Consecutive-frame agreement, hysteresis, cooldown intervals, and delayed endpointing may be tested to reduce repeated or premature actions. These are design options to evaluate, not assumed completed features.

## 3.3.10 Evaluation and Experimental Matrix

The core experiments are: (E1) Arabic-only DS-CNN and CRNN; (E2) English-only DS-CNN and CRNN; (E3) bilingual training on manually verified shared labels (if any); (E5) no augmentation versus noise and temporal shift; (E6) Log-Mel versus MFCC; (E7) absence versus presence of explicit silence/unknown training examples; and (E8) robustness across predefined noise levels and temporal offsets. A full-vocabulary bilingual model, KWT-1, TTS augmentation for Arabic, and float-versus-quantized model comparison are optional extensions.

Evaluation reports accuracy, macro-F1, per-class precision and recall, confusion matrices, FAR, and FRR. For streaming use, false triggers per hour and detection latency are recommended. Efficiency reporting includes parameter count, serialized model size, peak runtime memory, computational cost, and median/high-percentile inference latency on a specified device. Results are reported separately by language, model, class, noise condition, and speaker group. No numerical results are included until experiments have actually been run.

## 3.4 Detailed Proposed Solution and System Workflow

The detailed solution begins with a dataset or microphone audio segment. The file is validated, standardized to mono 16 kHz and one-second duration, and converted into Log-Mel or MFCC features. The KWS model predicts a command distribution including negative classes. The decision stage checks the predicted class and its confidence against a validation-selected threshold. An accepted command is mapped to an allowlisted application action. Unknown, silence, and low-confidence inputs are rejected and produce no action. In streaming mode, the pipeline returns to audio acquisition and processes the next segment until the application session ends.


END for one segment; streaming mode returns to audio acquisition.

*Figure 3.1. Main speech-command recognition pipeline from audio input to decision and application output.*

The following flowchart shows the repeated processing required in continuous operation. The loop returns to capture the next segment after each decision; the process ends only when the application session is stopped.

STOP when the application session ends.

*Figure 3.2. Streaming recognition loop with an explicit repetition path and session stop condition.*


## 3.5 Input-to-Output Summary

| Stage | Input | Operation | Output |
| --- | --- | --- | --- |
| Audio acquisition | Dataset file / microphone | Read or capture audio segment | Raw waveform |
| Validation and | Raw waveform | Validate; mono; 16 kHz; pad/crop to 1 s | Standardized |
| preprocessing |   |   | waveform |
| Feature extraction | Standardized waveform | Compute Log-Mel or MFCC features | Feature tensor |
| Classification | Feature tensor | Run trained KWS model | Class scores / |
|   |   |   | probabilities |
| Decision | Scores and threshold | Check negative class and confidence | Accepted command |
|   |   |   | or rejection |
| Action mapping | Accepted label | Map to allowlisted action | Application action; |
|   |   |   | otherwise no action |

*Table 3.5. Summary of the proposed methodology from input to output.*

## 3.6 Chapter Summary

This chapter described the Arabic and English datasets, their label alignment and limitations, the tools identified in the supplied exploratory notebook, and the methodology from dataset audit and audio input to application output. The workflow includes split preservation, audio validation, standardization, feature extraction, augmentation, model training, classification, confidence-based rejection, action mapping, and a repeated processing loop for streaming use. The diagrams follow the same stages described in the text.


## CHAPTER FOUR: METHODOLOGY CHAPTER FOUR: METHODOLOGY

CHAPTER FOUR: METHODOLOGY

## 4.1 Research Design and Experimental Strategy

The project follows an experimental machine-learning design for limited-vocabulary speech-command classification. The primary completed bilingual experiment uses a Depthwise Separable Convolutional Neural Network (DS-CNN) trained on a shared inventory of 19 command labels, together with the negative classes unknown and silence. Earlier language-specific experiments are treated as separate baselines and are not directly compared unless their label inventories and evaluation splits are identical. The report distinguishes completed implementation from planned extensions; a method is not described as evaluated unless an executed result is available.

## 4.2 Data Sources and Label Construction

The Arabic corpus is the Arabic Speech Commands dataset, whose supplied CSV manifests contain 12,000 labelled clips: 7,200 training, 2,400 validation, and 2,400 test examples. The English corpus used in the executed bilingual run is the Google Speech Commands v2 Kaggle copy previously audited in the project workflow. The 19 shared labels used in the bilingual experiment are backward, down, eight, five, forward, four, left, nine, no, one, right, seven, six, stop, three, two, up, yes, and zero. The mapping is identity by label name. This mapping is valid only to the extent that the Arabic dataset's folder labels correspond to the same lexical commands; the report therefore treats lexical verification as a documented limitation and does not claim that the model performs translation.

The combined dataset contains 21 classes: the 19 shared command labels, unknown, and silence. The executed feature set contained 77,605 examples with 59,987 training, 8,427 validation, and 9,191 held-out test examples. The class composition is not language-balanced: the training subset contains 3,420 Arabic target examples and 55,367 English target examples. This imbalance is a material threat to language-level generalization and motivates the subgroup evaluation recommended in Chapter Six.

## 4.3 Audio Pre-processing and Feature Representation

Each waveform is decoded as floating-point audio, converted to mono by channel averaging when needed, resampled to 16 kHz, and padded or cropped to 16,000 samples. The primary input representation is a Log-Mel spectrogram with 40 Mel bins. The feature tensor used by the bilingual run has shape 98 × 40 × 1 per example. Audio validation and manifest construction are performed before feature materialization. The project caches the resulting feature arrays to avoid repeated decoding and feature extraction.

For a discrete waveform x[n], the Short-Time Fourier Transform (STFT) is defined as:

where w is the analysis window, H is the hop size, N is the transform size, m indexes time frames, and k indexes frequency bins. Mel-filterbank energy is obtained by applying triangular filters to the power spectrum:

The Log-Mel feature is then L(m,b) = log(E(m,b) + ε), where is a small positive constant for numerical stability. These operations convert a waveform into a time–frequency representation suitable for


convolutional learning.

## convolutional learning. 4.4 DS-CNN Architecture and Training

The selected bilingual classifier is a DS-CNN. A depthwise convolution applies a spatial filter

4.4 DS-CNN Architecture and Training

independently to each input channel, while a pointwise 1 × 1 convolution combines the resulting

The selected bilingual classifier is a DS-CNN. A depthwise convolution applies a spatial filter channels. This factorization reduces the number of parameters compared with a conventional

convolution in many configurations. The selected model has 15,909 trainable parameters. The final

independently to each input channel, while a pointwise 1 × 1 convolution combines the resulting

classification layer produces a probability distribution over 21 classes using softmax.

channels. This factorization reduces the number of parameters compared with a conventional

For input feature tensor x, the model estimates pθ(y = c | x) for each class c. Training uses sparse

convolution in many configurations. The selected model has 15,909 trainable parameters. The final

categorical cross-entropy:

classification layer produces a probability distribution over 21 classes using softmax.

For input feature tensor x, the model estimates pθ(y = c | x) for each class c. Training uses sparse

where N is the number of training examples, y■ is the target class, and pθ is the model probability

categorical cross-entropy:

assigned to that class. The bilingual Run 2 training completed 35 epochs. The best validation loss was 0.79687 at epoch 34; the checkpoint from that epoch was restored. Final-epoch training accuracy was L_CE = −(1/N) log pθ(y■ | x■) 0.8445 and validation accuracy was 0.7773.

0.79687 at epoch 34; the checkpoint from that epoch was restored. Final-epoch training accuracy was The training subset is used to estimate model parameters. The validation subset is used to monitor

learning and select checkpoints or decision settings. The held-out test subset is reserved for final

0.8445 and validation accuracy was 0.7773.

reporting. The recorded bilingual Run 2 test evaluation includes 9,191 examples. The test results are reported as a single run; no mean or standard deviation across three independent seeds is available. This

4.5 Training, Validation, and Test Protocol

limitation is stated rather than implying statistical replication.

## where N is the number of training examples, y■ is the target class, and pθ is the model probability assigned to that class. The bilingual Run 2 training completed 35 epochs. The best validation loss was 4.5 Training, Validation, and Test Protocol

## The training subset is used to estimate model parameters. The validation subset is used to monitor learning and select checkpoints or decision settings. The held-out test subset is reserved for final 4.6 Evaluation Metrics

Accuracy is the proportion of correctly classified examples:

reporting. The recorded bilingual Run 2 test evaluation includes 9,191 examples. The test results are

reported as a single run; no mean or standard deviation across three independent seeds is available. This Accuracy = (TP + TN) / (TP + TN + FP + FN)

limitation is stated rather than implying statistical replication.

For multiclass classification, class-wise precision and recall are:

4.6 Evaluation Metrics Precision_c = TP_c / (TP_c + FP_c) ; Recall_c = TP_c / (TP_c + FN_c)

The F1-score is the harmonic mean of precision and recall:

Accuracy is the proportion of correctly classified examples:

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Macro-F1 is the unweighted mean of F1 across C classes:

For multiclass classification, class-wise precision and recall are:

Precision_c = TP_c / (TP_c + FP_c) ; Recall_c = TP_c / (TP_c + FN_c)

False Acceptance Rate (FAR) is the fraction of negative examples incorrectly accepted as target

commands. False Rejection Rate (FRR) is the fraction of target examples rejected or otherwise not

The F1-score is the harmonic mean of precision and recall:

correctly accepted. For the reported direct-argmax evaluation, FAR and FRR were computed without applying a separately tuned confidence-rejection threshold; this distinction is essential when interpreting F1_c = 2 × Precision_c × Recall_c / (Precision_c + Recall_c) the values.

## Macro-F1 is the unweighted mean of F1 across C classes: 4.7 Reproducibility and Implementation Details Macro-F1 = (1/C) Σ_c F1_c

The experiments were developed in Kaggle Notebooks using Python and a TensorFlow/Keras training

False Acceptance Rate (FAR) is the fraction of negative examples incorrectly accepted as target

pipeline, with NumPy and Pandas for data handling and scikit-learn metrics for evaluation. The bilingual Syrian Private University | Bilingual Speech-Activated Command Recognition | 2

commands. False Rejection Rate (FRR) is the fraction of target examples rejected or otherwise not

Run 2 checkpoint was saved as bilingual_shared19_ds_cnn_run2.keras under the project's experiment

correctly accepted. For the reported direct-argmax evaluation, FAR and FRR were computed without directory. The checkpoint size was approximately 0.284 MB. Exact package versions, GPU model, and a

applying a separately tuned confidence-rejection threshold; this distinction is essential when interpreting fully captured training configuration should be copied from the executed Kaggle environment before

submission; they are not inferred in this report.

the values.

The report's reproducibility package should include the notebook, manifest files, approved label map,

4.7 Reproducibility and Implementation Details configuration values, saved checkpoint, evaluation CSV files, and a README containing the exact

Kaggle dataset revisions and execution steps. The source notebook available for review contains code cells but not all executed outputs; consequently, numerical results in Chapter Five are taken only from the recorded Run 2 outputs supplied during project work, not from unexecuted notebook cells.

Syrian Private University | Bilingual Speech-Activated Command Recognition | 2


## CHAPTER FIVE: EXPERIMENTS AND RESULTS CHAPTER FIVE: EXPERIMENTS AND RESULTS

CHAPTER FIVE: EXPERIMENTS AND RESULTS

## 5.1 Experimental Run and Data Summary

The principal completed result reported in this chapter is Bilingual Shared-19 DS-CNN Run 2. The experiment used 77,605 feature examples across 21 classes. The held-out test set contained 9,191 examples. Training was completed for 35 epochs, and the checkpoint selected by validation loss was restored from epoch 34. The model contains 15,909 parameters and has a serialized checkpoint size of approximately 0.284 MB.

| Subset | Examples | Role |
| --- | --- | --- |
| Training | 59,987 | Parameter estimation |
| Validation | 8,427 | Checkpoint selection and development |
| Held-out test | 9,191 | Final evaluation |
| Total | 77,605 | All three subsets |

*Table 5.1. Bilingual Shared-19 feature examples by split.*

## 5.2 Overall Test Performance

Table 5.2 reports the available held-out test metrics. Accuracy was 0.7870 and Macro-F1 was 0.7750. The close values indicate that the overall score is not solely driven by the largest classes; however, per-class results show a substantial weakness in the unknown category.

| Metric | Result |
| --- | --- |
| Accuracy | 0.7870 |
| Macro Precision | 0.7770 |
| Macro Recall | 0.7903 |
| Macro-F1 | 0.7750 |
| Weighted F1 | 0.7700 |
| Parameter count | 15,909 |
| Checkpoint size | 0.284 MB |
| Evaluation runtime | 1.24 s |

*Table 5.2. Overall held-out test results for Bilingual Shared-19 DS-CNN Run 2.*


*Figure 5.1. Overall held-out test metrics for Bilingual Shared-19 DS-CNN Run 2.*

## 5.3 Per-class Performance

The class-level results show strong recognition for one (F1 = 0.9134), silence (0.9231), six (0.8646), right (0.8521), up (0.8493), and stop (0.8476). The weakest classes are unknown (0.1644), forward (0.5561), and backward (0.6651). The unknown class has recall 0.1017, meaning that only a small fraction of true unknown examples were identified as unknown.


## Per-class F1-score — Bilingual DS-CNN Run 2

Fl-score

*Figure 5.2. Per-class F1-score on the held-out test set.*

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| unknown | 0.4296 | 0.1017 | 0.1644 | 600 |
| silence | 0.8889 | 0.9600 | 0.9231 | 150 |
| forward | 0.6158 | 0.5070 | 0.5561 | 215 |
| backward | 0.7202 | 0.6178 | 0.6651 | 225 |
| one | 0.8971 | 0.9303 | 0.9134 | 459 |
| right | 0.9255 | 0.7895 | 0.8521 | 456 |
| stop | 0.7686 | 0.9448 | 0.8476 | 471 |
| six | 0.8257 | 0.9075 | 0.8646 | 454 |

*Table 5.3. Selected class-level test results; the complete per-class table should be included in Annex B.*

## 5.4 Negative-class Error Analysis

The reported direct-argmax FAR is 0.7227, while FRR is 0.0114. Under the definitions used in the evaluation, FAR measures negative examples classified as target commands, and FRR measures target examples that are not correctly accepted. The combination of high FAR and low FRR indicates a strong


tendency to accept inputs as commands. The result is consistent with the low recall of the unknown class. The FAR value must not be described as a threshold-optimized operating point because the reported calculation did not apply a separately selected validation threshold.

## Open-set error rates (direct argmax evaluation)

*Figure 5.3. FAR and FRR reported for direct-argmax evaluation.*

## 5.5 Training Behaviour

The bilingual Run 2 training log reports a best validation loss of 0.79687 at epoch 34 out of 35. At epoch 35, training accuracy was 0.8445 and validation accuracy was 0.7773. The approximate difference of 0.0672 indicates a train–validation gap. It is evidence of a generalization gap but does not, by itself, establish severe overfitting. A full epoch-by-epoch training and validation curve should be inserted from the saved History object if available. It is not reconstructed here because the complete history series was not supplied.

## 5.6 Comparison with Earlier Experiments

The project previously recorded an English DS-CNN test accuracy of 0.8515 and Macro-F1 of 0.8343, as well as an Arabic negative-class validation target accuracy of 0.7988. These values are not directly comparable with the bilingual test result because the language, label inventory, and/or evaluation split differ. The English CRNN validation accuracy of 0.9368 is also a validation result, not a held-out test result. Therefore, no claim of superiority or inferiority is made from these cross-experiment numbers. A fair comparison requires the same test items, class inventory, and metric definitions.

## 5.7 Efficiency

The bilingual model contains 15,909 parameters and the saved checkpoint is approximately 0.284 MB. The reported evaluation runtime is 1.24 seconds for the evaluated test batch/workflow in the recorded environment. This value is not a single-utterance latency measurement and should not be presented as such. A deployment claim requires batch-size-one latency, hardware details, memory measurement, and ideally median and 95th-percentile timings.


Figure 5.4. Complete Per-class F1-score

*Figure 5.4. Complete Per-class F1-score*

All 21 output classes. Values are taken from the held-out test per-class metrics.


*Figure 5.5. Per-class Precision, Recall and F1-score*

Class-level metrics for the 19 shared commands, unknown and silence.

*Figure 5.6. Held-out Test Support by Class*

Number of held-out test examples contributing to each class metric.


## 6.4 Ethical and Safe-use Considerations CHAPTER SIX: DISCUSSION AND CONCLUSION CHAPTER SIX: DISCUSSION AND CONCLUSION

The system is limited to a predefined vocabulary and should not be represented as unrestricted speech

may cause unintended application actions.

Incorrect

ion.

or

Until false acceptance is reduced and the application layer is tested, the model should be used for demonstrations or low-risk actions only. Sensitive recordings should not be collected or redistributed without appropriate consent and compliance with dataset terms. The model should provide a no-action outcome for rejected or uncertain inputs.

## 6.5 Objectives Revisited

| Objective | Evidence available | Status |
| --- | --- | --- |
| Build language-specific baselines | Arabic and English experiments are recorded, but their splits and metrics differ. | Partly met |
| Compare DS-CNN and CRNN | Some DS-CNN/CRNN validation results exist; no matched bilingual test comparison is available. | Partly met |
| Build a bilingual shared-label model | The experiment uses 19 shared labels and 21 output classes; lexical equivalence still requires | Partly met |
|   | verification. |   |
| Evaluate unseen-speaker generalization | The Arabic split audit reports no speaker overlap; bilingual language-level evidence is incomplete. | Partly met |
| Measure classification and efficiency | Accuracy, Macro-F1, class metrics, parameter count, checkpoint size and evaluation runtime are | Partly met |
|   | available. |   |
| Reliable unknown/silence rejection | Silence detection is strong; unknown recall is weak and direct-argmax FAR is high. | Not met |

## 6.6 Recommendations and Future Work

The next work should be prioritized as follows. (1) Preserve 1

report separate Arabic and English test metrics. (2) Revisit the bilingual sampling strategy using

or temper: based ling, applied to training data only. (3) Split background-noise source

recordings before generating silence windows, then create each subset from its own sources. (4) Select a confidence threshold on validation data and report the resulting FAR-FRR curve on the fixed test set only once for final assessment. (5) Expand and diversify unknown examples, including out-of-vocabulary speech, while checking that they do not contain target commands. (6) Repeat the final configuration with at least three random seeds if computational resources permit, reporting mean and standard deviation. (7) Measure single-example inference latency and memory on the intended deployment device.

data through luation and

## 6.7 Conclusion

This project developed and evaluated a compact DS-CNN for a shared Arabic-English speech-command vocabulary. The Bilingual Shared-19 Run 2 achieved 0.7870 accuracy and 0.7750 Macro-F1 on a held-out test set of 9,191 examples, using a model with 15,909 parameters and an approximately 0.284 MB checkpoint. The model recognized several command classes with F1 above 0.84, while unknown detection remained weak (F1 = 0.1644; recall = 0.1017). The high direct-argmax FAR of 0.7227 shows

that rejection

establishes a useful compact baseline, while language-balanced evaluation and improved unknown rejection remain necessary before practical deployment.

is not yet adeq for reliable

. The work therefore

## REFERENCES AND REPORT COMPLETION NOTES


The existing first three chapters and their six references are retained from the submitted report. The sources below extend the bibliography with established works directly relevant to speech-command

The existing first three chapters and their six references are retained from the submitted report. The

datasets, depthwise separable convolution, recurrent networks, augmentation, and model evaluation.

sources below extend the bibliography with established works directly relevant to speech-command Before final submission, the team should verify bibliographic metadata and ensure that every source is

datasets, depthwise separable convolution, recurrent networks, augmentation, and model evaluation. actually consulted and cited in the relevant chapter.

- Before final submission, the team should verify bibliographic metadata and ensure that every source is [7] S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing actually consulted and cited in the relevant chapter. Internal Covariate Shift,” in Proc. ICML, 2015.

- [7] S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing [8] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in Proc. ICLR, 2015.

- Internal Covariate Shift,” in Proc. ICML, 2015. [9] A. Howard et al., “MobileNets: Efficient Convolutional Neural Networks for Mobile Vision [8] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in Proc. ICLR, 2015. Applications,” arXiv:1704.04861, 2017.

- [9] A. Howard et al., “MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Recognition,” in Proc. Interspeech, 2019. [10] D. S. Park et al., “SpecAugment: A Simple Data Augmentation Method for Automatic Speech

- Applications,” arXiv:1704.04861, 2017. [10] D. S. Park et al., “SpecAugment: A Simple Data Augmentation Method for Automatic Speech [11] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.

- Recognition,” in Proc. Interspeech, 2019. [12] K. Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” in Proc. EMNLP, 2014.

- [11] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997. [13] P. Warden, “Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition,” arXiv:1804.03209, 2018.

- [12] K. Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical [14] A. Ghandoura, F. Hjabo, and O. Al Dakkak, “Building and benchmarking an Arabic Speech Machine Translation,” in Proc. EMNLP, 2014. Commands dataset for small-footprint keyword spotting,” Engineering Applications of Artificial Intelligence, vol. 102, Art. 104267, 2021.

[13] P. Warden, “Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition,”

The department guideline requires a larger literature base for a graduation project (at least 20 references)

arXiv:1804.03209, 2018.

and a comparison of at least four studies using the same dataset and metric. The current bibliography should therefore be expanded only after the team has read and verified additional relevant papers. No

[14] A. Ghandoura, F. Hjabo, and O. Al Dakkak, “Building and benchmarking an Arabic Speech

cross-dataset performance table is fabricated in this report.

Commands dataset for small-footprint keyword spotting,” Engineering Applications of Artificial

## Intelligence, vol. 102, Art. 104267, 2021. APPENDIX A — REPRODUCIBILITY ITEMS

The department guideline requires a larger literature base for a graduation project (at least 20 references)

The following artifacts should accompany the final submission: the executed Kaggle notebook; exact

and a comparison of at least four studies using the same dataset and metric. The current bibliography

dataset identifiers and revisions; Arabic and English manifests; the approved 19-label mapping with its

should therefore be expanded only after the team has read and verified additional relevant papers. No verification record; feature configuration; training configuration and random seed; best checkpoint;

cross-dataset performance table is fabricated in this report. evaluation summary JSON; per-class metrics CSV; confusion-matrix CSV; and the commands or

notebook sequence required to reproduce the main result.

## The following artifacts should accompany the final submission: the executed Kaggle notebook; exact APPENDIX A — REPRODUCIBILITY ITEMS APPENDIX B — RESULTS THAT MUST NOT BE OVER-CLAIMED

dataset identifiers and revisions; Arabic and English manifests; the approved 19-label mapping with its

The bilingual test score is a pooled result. It does not establish equal Arabic and English performance.

verification record; feature configuration; training configuration and random seed; best checkpoint; The English DS-CNN test score and Arabic validation target accuracy are from different evaluation

evaluation summary JSON; per-class metrics CSV; confusion-matrix CSV; and the commands or conditions and must not be used as a fair model ranking. The reported 1.24-second runtime is an

evaluation-workflow measurement, not a measured single-utterance latency. FAR and FRR are

notebook sequence required to reproduce the main result.

APPENDIX B — RESULTS THAT MUST NOT BE Syrian Private University | Bilingual Speech-Activated Command Recognition | 10

direct-argmax rates and are not the output of a validation-tuned rejection threshold. The exact confusion OVER-CLAIMED pairs and confidence distribution are omitted until the underlying prediction arrays or complete CSV are available.

The bilingual test score is a pooled result. It does not establish equal Arabic and English performance.

The English DS-CNN test score and Arabic validation target accuracy are from different evaluation

conditions and must not be used as a fair model ranking. The reported 1.24-second runtime is an

evaluation-workflow measurement, not a measured single-utterance latency. FAR and FRR are

Syrian Private University | Bilingual Speech-Activated Command Recognition | 10


## REFERENCES

- [1] Ghandoura, A., Hjabo, F., & Al Dakkak, O. (2021). Building and benchmarking an Arabic Speech Commands dataset for small-footprint keyword spotting. Engineering Applications of Artificial Intelligence, 102, Article 104267. https://doi.org/10.1016/j.engappai.2021.104267

- [2] Warden, P. (2018). Speech Commands: A dataset for limited-vocabulary speech recognition. arXiv. https://arxiv.org/abs/1804.03209

- [3] Sainath, T. N., & Parada, C. (2015). Convolutional neural networks for small-footprint keyword spotting. In Proceedings of Interspeech 2015 (pp. 1478–1482). https://doi.org/10.21437/Interspeech.2015-352

- [4] Zhang, Y., Suda, N., Lai, L., & Chandra, V. (2017). Hello Edge: Keyword spotting on microcontrollers. arXiv. https://arxiv.org/abs/1711.07128

- [5] Berg, A., O’Connor, M., & Cruz, M. T. (2021). Keyword Transformer: A self-attention model for keyword spotting. In Proceedings of Interspeech 2021 (pp. 4249–4253). https://doi.org/10.21437/Interspeech.2021-1286

- [6] Davis, S. B., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(4), 357–366. https://doi.org/10.1109/TASSP.1980.1163420

- [7] Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., & Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. In Proceedings of Interspeech 2019 (pp. 2613–2617). https://doi.org/10.21437/Interspeech.2019-2680

- [8] Kurelli, N. (n.d.). Google Speech Commands [Data set]. Kaggle. https://www.kaggle.com/datasets/neehakurelli/google-speech-commands. Exact archive revision and inventory are pending execution of the supplied EDA notebook against this source.

- [9] Ghandoura, A. (n.d.). Arabic Speech Commands Dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/abdulkaderghandoura/arabic-speech-commands-dataset.
