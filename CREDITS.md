# Modern Off-Road Vehicles: credits and third-party notices

The mod's code is licensed under the GNU GPL v3.0 (`LICENSE`). Its content (models, textures, sounds, lang text,
documentation and screenshots) is licensed under Creative Commons Attribution-ShareAlike 4.0 (`LICENSE-CONTENT`).
The third-party work below keeps its own licence.

## Engine sounds

The petrol engines' loops, starts, stops and afterfire pops in `assets/morvehicles/sounds/engine/` are rendered with
[Engine Simulator](https://github.com/ange-yaghi/engine-sim) by AngeTheGreat (Ange Yaghi), including its exhaust
impulse responses, under the MIT licence below. The pickup's V8 script (`tools/esim/engines/v8x5000.mr`) follows the
layout of that project's example `07_gm_ls.mr`. The golf cart's electric drive (`tools/gen_electric.py`), the gear
changes (`tools/gen_sounds.py`), the UTV's turbo whistle and blow-off, and the clunker's kick
starter, the hiss of its leaking pipe and its rattles are synthesised by this mod's own scripts,
without recordings or third-party material. The source patches in `tools/esim/patches/` are changes to that project
and are under the same licence.

The petrol engines' tone is matched to "Quad - Accelerations" by Joseph Sardin, [BigSoundBank.com](https://bigsoundbank.com) (CC0).
Earlier versions of the ATV's sound (0.303.0-pre.4 to pre.7) were built from that recording and "Quad - stopped" by the
same author (CC0). The recordings themselves are not included.

### Engine Simulator licence (MIT)

```
Copyright 2022 AngeTheGreat (Ange Yaghi)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Screenshot tools

`tools/shots/shotbot` is a fork of the ShotBot screenshot driver from
[VS-Backrooms](https://github.com/jeffreyhockema/VS-Backrooms) (GPL v3.0).

## Vintage Story

Vintage Story and its own files remain the property of Anego Studios. This mod is unofficial. It references the
game's textures, shapes and sounds by name rather than including them.
