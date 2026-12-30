# Bundled Sample Images (CDnet 2014)

This lightweight folder (`~157 KB` total) contains five real reference/current frame pairs and their matching ground-truth masks from the **CDnet 2014 Change Detection Dataset** so the web studio (`app.py`) and CLI (`main.py`) can be demonstrated immediately after `git clone` without downloading multi-gigabyte archives.

| Scene | Reference Frame | Current Frame | Ground-Truth Mask |
|---|---|---|---|
| `highway` | `samples/highway/input/in000470.jpg` | `in000530.jpg` | `gt000530.png` |
| `office` | `samples/office/input/in000570.jpg` | `in001050.jpg` | `gt001050.png` |
| `peopleInShade` | `samples/peopleInShade/input/in000250.jpg` | `in000450.jpg` | `gt000450.png` |
| `pedestrians` | `samples/pedestrians/input/in000300.jpg` | `in000450.jpg` | `gt000450.png` |
| `busStation` | `samples/busStation/input/in000295.jpg` | `in000550.jpg` | `gt000550.png` |

## Attribution & Licence

All sample images and ground-truth masks originate from **CDnet 2014** (Wang et al., *CDnet 2014: An Expanded Change Detection Benchmark Dataset*, IEEE CVPRW 2014): https://www.changedetection.net/  
Used strictly for non-commercial academic/educational research and evaluation. See [datasets/READ.md](../datasets/READ.md) for full-sequence download links.
