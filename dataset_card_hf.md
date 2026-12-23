---
license: cc-by-4.0
task_categories:
- other
language:
- en
tags:
- imu
- inertial-sensors
- accelerometer
- gyroscope
- time-series
- sensor-data
- wearable
- wearables
- handwriting
- handwriting-recognition
- online-handwriting
- text-entry
- gesture-recognition
- hand-gestures
- human-activity-recognition
- human-computer-interaction
- smart-ring
- tap-strap
- smart-glasses
- ar-glasses
- xr
- ctc
- benchmark
pretty_name: Finger IMU Handwriting and Gestures
size_categories:
- n<1K
configs:
- config_name: letters
  data_files: data/letters.parquet
  default: true
- config_name: words
  data_files: data/words.parquet
- config_name: gestures
  data_files: data/gestures.parquet
---

# Finger IMU Handwriting and Gestures

Motion recordings from a Tap Strap 2 (a strap worn across the five fingers) while the wearer writes
letters and words with a finger on a table and makes thumb gestures in a fist. Every recording is
labelled with what was written or done. It comes with the trained models, the results on held-out
data, and the scripts to record your own hand and train your own models.

The idea is the one behind Meta's Neural Band: control a pair of glasses with small hand movements,
write text by tracing letters on any surface, scroll by sliding your thumb along your index finger.
Meta reads muscle signals at the wrist. This asks how far you get with plain motion sensors on the
fingers, using hardware anyone can buy. Public motion-sensor handwriting data is mostly sensor pens
on paper (OnHW) or controllers waved in the air (6DMG); this is a finger on a surface, seen by one
motion sensor on the thumb and an accelerometer on each of the five fingers.

Code (record your own hand, train, run it live):
[github.com/angeloasante/finger-imu-handwriting-gestures](https://github.com/angeloasante/finger-imu-handwriting-gestures).
The same scripts are in `scripts/` here.

![The word "quickly" as two of the sensors see it](charts/word_signal.png)

## What's in it

| | |
|---|---|
| Letters | 635 single lowercase letters, 5 sessions, about 24 of each letter |
| Words | 120 common English words written at natural speed, 2 sessions, 718 letters in all |
| Gestures | 200 thumb gestures in a fist, 2 sessions: `forward`, `back`, `tap`, `double`, `rest` |
| Sensors | 21 channels at about 200 readings a second (below) |
| Wearer | 1 person, right hand |
| Device | Tap Strap 2, firmware 2.7.0, raw sensor mode |
| Models | letters, words and gestures, as safetensors |

```
data/
  letters.parquet                 one row per letter: label + the 21-channel signal at 200 Hz
  words.parquet                   one row per word
  gestures.parquet                one row per gesture
  channels.json                   channel names, order and units
  sessions/<name>/stream.jsonl.gz the full sensor stream of each session, with markers
  sessions/<name>/meta.json       how the session was recorded
models/                           letters_v1, words_v1, gestures_v1 (.safetensors + .json)
scripts/                          record, train, test, run live (see "Reproduce it")
results/summary.json              every number in this card
charts/                           the figures in this card
```

### The 21 channels

| columns | sensor | unit |
|---|---|---|
| 0-2 | thumb motion sensor, turning rate x, y, z | degrees per second |
| 3-5 | thumb motion sensor, acceleration x, y, z | g |
| 6-8 | thumb finger accelerometer x, y, z | g |
| 9-11 | index finger accelerometer | g |
| 12-14 | middle finger accelerometer | g |
| 15-17 | ring finger accelerometer | g |
| 18-20 | little finger accelerometer | g |

Only the thumb has a sensor that measures turning. The other fingers feel acceleration only, which
includes gravity, so a still finger reads about 1 g split across its three axes according to how it
is angled.

### The parquet columns

| column | meaning |
|---|---|
| `id` | session and position in it, such as `s04_017` |
| `session` | `s01` to `s05` (letters), `w01`, `w02` (words), `g01`, `g02` (gestures) |
| `label` | the letter, the word, or the gesture |
| `writing_style` | letters and words only: `index finger only` (s01 to s03) or `whole hand` (s04, s05, words) |
| `duration_s`, `n_steps` | length of the signal |
| `signal` | `n_steps` rows of 21 values, resampled to exactly 200 Hz |

Load it with:

```python
from datasets import load_dataset
import numpy as np
letters = load_dataset("travis-moore/finger-imu-handwriting-gestures", "letters", split="train")
x = np.array(letters[0]["signal"])     # (520, 21): 2.6 s at 200 Hz
```

The other two are `"words"` and `"gestures"`.

## How it was recorded

- **Device:** Tap Strap 2 on the right hand, connected to a MacBook Air (Apple M4) over Bluetooth,
  in its raw sensor mode through Tap's Python SDK (`tap-python-sdk` 1.0.0). Raw mode needs
  "Developer mode" switched on in the TapManager phone app; without it two fingers stream zeros.
  Ranges: finger accelerometers 4 g, thumb gyro 500 degrees per second, thumb accelerometer 4 g.
- **Letters:** the computer says a letter, the strap gives one short buzz, the wearer writes that
  lowercase letter once on a table, and two short buzzes end the turn. Each turn is 2.6 seconds.
  26 letters, 5 times each, in random order, about 11 minutes a session.
  In sessions `s01` to `s03` only the index finger moved. In `s04` and `s05` the whole hand moved
  with the index finger leading, which the wearer found more natural. Session `s03` stops at 116
  letters because the strap's battery ran out.
- **Words:** the word is shown on screen and spoken, one buzz starts the turn, and the wearer writes
  the whole word at their normal speed with the letters joined. The turn ends by itself once the
  hand has been still for a second. The published signal runs from 0.35 s before the hand started
  moving to 0.3 s after it stopped. The pace was about 1.2 to 1.4 seconds a letter. Words are
  common English words of 2 to 7 letters, picked so rare letters still come up.
- **Gestures:** loose fist, thumb resting on the side of the index finger. `forward` slides the
  thumb towards the fingertip, `back` towards the knuckle, `tap` taps the index once, `double` taps
  twice, `rest` does nothing. One buzz, 1.6 seconds, two buzzes. `g01` has all five (20 each);
  `g02` drops `double` (25 each of the other four).
- **Labels are per turn:** a recording labelled `k` is what the sensors read while the wearer was
  asked to write `k`. Nobody checked each one by eye, so a few will be wrong or late. In `s01`,
  8 letters show almost no movement. In the gesture sessions the thumb is often still settling at
  the start of a `rest` turn.
- **Timing:** each reading carries the strap's own clock in milliseconds (`ts`) and the time it
  reached the computer in seconds from the start of the session (`h`). The markers use `h`.

![One recording of each gesture](charts/gesture_signals.png)

## Results

One wearer, so read these as a first data point. Every number is from data the model did not train
on, and where it says "another session" the test data comes from a different sitting. Training is
not fully repeatable on Apple hardware, so rerunning a script moves a result by a few points: a
rerun of the gesture test from these files gave 88%, 81% and 93% where the table says 86%, 82% and 89%.

### Fist gestures

A small network (two convolution stages and a bidirectional GRU) on the 1.6-second window.

| test | right |
|---|---|
| trained on `g01`, read `g02` | 86% |
| trained on `g02`, read `g01` | 82% |
| both sessions mixed, 5 rounds | **89%** |
| the same using only the thumb's motion sensor | 82% to 87% |

`forward` and `back` were swapped once in 90 swipes. Most mistakes involve `rest`. `double` was
dropped after the first session, where it was confused with `tap` 12 times in 40; counting two taps
in code is more reliable. The thumb sensor alone does as well as all 21 channels, so these gestures
should carry over to any device with a motion sensor on the thumb.

![Gesture confusion](charts/gestures_confusion.png)

### Single letters

The same network on the 2.6-second window, 26 classes, chance 4%.

| trained on | right letter | right letter in the top 3 |
|---|---|---|
| 1 session, read another | 24% | 44% |
| 2 sessions, read the third | 49% | 69% |
| 3 sessions, read the fourth | 52% | 74% |
| the thumb's motion sensor only, 2 sessions | 23% | 42% |

Here the finger sensors matter: all 21 channels read twice as many letters as the thumb alone.
When the writing style changed from index-only to whole-hand, a model trained on one style read the
other poorly (18% to 31%), and training on both brought the whole-hand sessions to 55% right and
72% to 81% in the top 3.

A word list fixes a lot of this. Letters from an unseen session, strung into 1,500 common words,
spell the word correctly 1% of the time; picking the most likely word from a 50,000-word list gets
the word right 50% of the time and into the top 3 66% of the time.

![Letters by amount of training](charts/letters_by_sessions.png)
![Per letter](charts/letters_per_letter.png)

### Whole words at natural speed

A network that reads the whole word and outputs letters without being told where each one is (CTC),
followed by the most likely word from the 30,000 most common English words.

| trained on | letters wrong | right word | right word in the top 3 |
|---|---|---|---|
| 40 real words | 93% | 0% | 0% |
| made-up words only (single letters sped up and joined) | 89% | 0% | 0% |
| made-up warm-up, then 40 real words plus made-up | 63% | 13% | 17% |
| the same with 80 real words from two sittings | 53% | **28%** | **42%** |
| one sitting only (60 words), read the other sitting | 73% | 2% | 5% |

This is early. Neither real nor made-up words work alone; together they do, and doubling the real
words more than doubled the accuracy. Reading a sitting the model has never seen is still poor.

![Words by training data](charts/words_training.png)

### What did not help

Giving the thumb half of the letter model a head start on 18,353 public air-written letters (6DMG
and a glove dataset) made no difference: 40% against 39% from scratch. A controller waved in the
air moves differently from a thumb riding along while the index finger writes on a table. Those
datasets are not included here.

## Models

| file | reads | input | trained on |
|---|---|---|---|
| `models/gestures_v1` | forward, back, tap, rest | 1.6 s, 21 channels at 100 Hz | 180 gestures (`g01` + `g02`) |
| `models/letters_v1` | one lowercase letter | 2.6 s, 21 channels at 100 Hz | 636 letters (`s01` to `s05`) |
| `models/words_v1` | a word, as letters (CTC) | any length, 21 channels at 100 Hz | 120 words plus made-up words |

The models take the signal at 100 Hz, so halve the 200 Hz parquet signal (`x[::2]`) and remove the
mean of the 18 acceleration channels before feeding it in; `scripts/train_letters.py` shows the
exact steps. The files are 1.8 to 3.3 MB. They are one person's hand on one strap: use them as a starting point and
train on your own recordings, which takes about ten minutes of recording per session.

The gestures are also published as their own model page, with a version that needs only the thumb's
motion sensor (the part a smart ring has) and a ready-made loader:
[travis-moore/thumb-imu-gestures](https://huggingface.co/travis-moore/thumb-imu-gestures).

## Limits

- One person, one strap, one hand, a table in one room. Nothing here says how it works for anyone
  else.
- Small. 24 examples per letter and 120 words is far less than handwriting models usually get.
- Labels come from prompts, not from checking each recording.
- Letters were written one at a time, slowly, in a fixed 2.6-second turn. The letter model does not
  read writing at normal speed; that is what the word data is for.
- The strap has no turning sensor on the index finger, the finger that does the writing.
- The live gesture test still fires on thumb movements that are not gestures.

## Reproduce it

You need a Tap Strap 2 with Developer mode on, a Mac, and [uv](https://docs.astral.sh/uv/). Recording
uses the Mac's `say` voice. Run everything from `scripts/`.

```bash
cd scripts
RUN="uv run --python 3.12 --with numpy --with torch --with safetensors --with wordfreq --with aiohttp --with tap-python-sdk python"
export TAP_DATA=../data/sessions            # where sessions are read from and saved to

$RUN check_strap.py 6                        # is every sensor streaming?
$RUN record_gestures.py --name g03 --only forward,back,tap,rest --reps 25
$RUN train_gestures.py $TAP_DATA/g01-gestures $TAP_DATA/g02-gestures     # test across sessions
$RUN save_gestures.py ../models/my_gestures $TAP_DATA/g01-gestures $TAP_DATA/g02-gestures $TAP_DATA/g03-gestures
$RUN live_gestures.py ../models/my_gestures  # then open http://127.0.0.1:8767
```

| script | what it does |
|---|---|
| `check_strap.py` | streams the raw sensors for a few seconds and reports the rate and range of every channel |
| `record_letters.py`, `record_words.py`, `record_gestures.py` | the guided recordings described above |
| `train_letters.py` | trains the letter model, testing on one held-out session at a time |
| `train_words.py` | trains the word model three ways and tests on held-out words (`BY_SESSION=1` to hold out a session) |
| `train_gestures.py` | one gesture session reads the other, then both mixed |
| `train_thumb_gestures.py` | trains and tests the four-gesture models on the thumb sensor only and on all channels, and saves both |
| `save_letters.py`, `save_words.py`, `save_gestures.py` | train on everything given and save a model |
| `word_guesser.py`, `simulate_words.py` | the word list step, and the simulation of words from letters |
| `live_gestures.py`, `live_letters.py` | pages on your own machine that read the strap live |
| `build_dataset.py`, `make_charts.py` | rebuild `data/` and `charts/` from recorded sessions |

To use another device, write its readings in the same `stream.jsonl` layout (one line per reading,
`imu` with 6 values and `accl` with 15) and the training scripts work unchanged. The gesture model
needs only the first 6 channels.

Please share your own sessions (another hand, another strap, another surface): the numbers here are
from one person.

## License and consent

Data and models: CC BY 4.0. Code: MIT. The wearer recorded and published these knowingly. The
recordings are motion readings only; there is no audio, video or location, and the strap's serial
number has been removed. Not affiliated with Tap Systems or Meta.

## Author

Built by **Angelo Asante**, a software engineer working on AI assistants, speech models for African
languages and interfaces for smart glasses.

- Portfolio: [angeloasante.com](https://angeloasante.com)
- GitHub: [github.com/angeloasante](https://github.com/angeloasante)
- Hugging Face: [huggingface.co/travis-moore](https://huggingface.co/travis-moore)

If you use this, a link back or a note about what you built is appreciated.
