# Vowel Crypt

[![skills.sh](https://skills.sh/b/Cruz1122/vowel-crypt/vowel-crypt)](https://skills.sh/Cruz1122/vowel-crypt/vowel-crypt)
[![PyPI](https://img.shields.io/pypi/v/vowel-crypt.svg)](https://pypi.org/project/vowel-crypt/)
[![npm](https://img.shields.io/npm/v/vowel-crypt.svg)](https://www.npmjs.com/package/vowel-crypt)
[![release](https://img.shields.io/github/v/release/Cruz1122/vowel-crypt)](https://github.com/Cruz1122/vowel-crypt/releases/latest)
[![license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI downloads](https://img.shields.io/pypi/dm/vowel-crypt)](https://pypi.org/project/vowel-crypt/)
[![npm downloads](https://img.shields.io/npm/dm/vowel-crypt)](https://www.npmjs.com/package/vowel-crypt)

**A mumbling generator in nine languages, built for coding agents.** Give an agent text and a bank of recorded vowels. It returns deterministic speech-like mumbling with the shape of a question, a statement or an outburst, plus timing JSON you can use for mouth shapes, edits or sync.

Use it for game NPCs, animatics, prototype voice-over, alien chatter or any scene that needs voice-shaped sound without real words.

[![Nine languages rendered from the same vowel bank, with actual waveforms and vowel timings](assets/readme/nine-languages.gif)](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/listen-nine.mp3)

[**Hear the nine-language reel**](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/listen-nine.mp3) · [Download the vowel bank and CLI](https://github.com/Cruz1122/vowel-crypt/releases/latest)

## Hear one line across the nine languages

Every sample asks the same question and uses the same reference bank. Listen for how the vowels, pauses and question contour change.

**Start here** · [Spanish `es-CO`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-CO-question.wav) · [English `en`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/en-question.wav) · [Portuguese `pt`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/pt-question.wav)

**More of the cast** · [French `fr`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/fr-question.wav) · [German `de`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/de-question.wav) · [Russian `ru`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/ru-question.wav)

**Different writing systems** · [Japanese `ja`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/ja-question.wav) · [Mandarin `zh`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/zh-question.wav) · [Arabic `ar`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/ar-question.wav)

<details>
<summary>Hear the Spanish regional presets and the later Italian preset</summary>

[Colombia `es-CO`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-CO-question.wav) · [Latin America `es-419`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-419-question.wav) · [Spain `es-ES`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-ES-question.wav) · [Italian `it`](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/it-question.wav)

The regional presets shape rhythm and intonation. Each bank supplies the speaker’s timbre.
</details>

## Give an agent a mumbling pass

> Render this script as mumbling for each locale I list. Reuse the same bank for a consistent speaker, assign stable seeds and return WAVs plus timing JSON. Flag any take with a hard join or a suspiciously long pause, and keep each WAV matched to its timings.

1. **Choose a timbre and language.** Give the agent a bank of recorded vowel units or vowel-to-vowel transitions — one bank per timbre. Pick a dialect preset for cadence, use a stable seed for repeatable takes, and reuse the same bank across languages when you want a consistent speaker.
2. **Render the takes.** The CLI writes a WAV and optional timing JSON with word and vowel events. Use the audio for NPC dialogue, animatics, placeholder voice-over or any mumbling a scene needs; use the timings to animate a mouth or line up edits. Different banks give different speakers, and stable seeds make every take reproducible.
3. **Inspect rough takes.** Pair it with [Gravewave Audio](https://github.com/Cruz1122/gravewave-audio) so a vision-capable agent can open the waveform and spectrogram, flag a vowel transition that looks like a hard cut, and compare a new render with the same seed. Audition flagged takes before replacing assets.

[See an annotated take](assets/readme/timing-proof.webp) · [Read its actual timing JSON](assets/readme/ja-timings.json)

Use two takes to test the workflow. Keep the Spanish words, bank and seed fixed. Compare the [statement](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-CO-statement.wav) with the [question](https://raw.githubusercontent.com/Cruz1122/vowel-crypt/main/assets/readme/es-CO-question.wav) or give a vision-capable agent the [paired spectrogram](assets/readme/statement-vs-question.png) to inspect the ending.

## Run it

**For a coding agent**

```sh
npx skills add Cruz1122/vowel-crypt --skill vowel-crypt
```

**For the local CLI**

```sh
pipx install 'vowel-crypt==0.2.0'
git clone --depth 1 --branch v0.2.0 https://github.com/Cruz1122/vowel-crypt.git
cd vowel-crypt
vowel-crypt dialects
vowel-crypt render --bank examples/reference-bank/bank.json --dialect es-CO \
  --text '¿Oíste la campana?' --seed 7 --out reply.wav --timings reply.json
```

<details>
<summary>Render native-script text</summary>

Install eSpeak NG for phoneme extraction where the preset calls for it. Japanese text with kanji can use the `kakasi` command from PyKakasi for its reading. Both tools run locally and supply text or phonemes. The recording bank supplies the audio. Arabic works with ordinary spelling and accepts vowel marks for more control.

```sh
pipx install pykakasi  # supplies the separate kakasi command
vowel-crypt render --bank examples/reference-bank/bank.json --dialect ja \
  --text '鐘の音が聞こえましたか？' --seed 7 --out reply-ja.wav --timings reply-ja.json
```
</details>

<details>
<summary>Vowel Crypt artwork</summary>

<img src="assets/readme/cover.webp" width="430" alt="Gothic engraving of a stone mask breathing violet threads beneath a cathedral arch">
</details>

[Reference recordings and audio license](examples/reference-bank/PROVENANCE.md) · [MIT code license](LICENSE)
