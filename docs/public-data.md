# Public datasets and upstream frameworks

robopolicy can inspect and download public datasets independently of robogogogo.
Install `pip install -e '.[hub]'` in a local virtual environment. No simulator
package is included in that extra.

```sh
robopolicy dataset inspect --repo-id lerobot/svla_so100_pickplace
robopolicy dataset download --repo-id lerobot/svla_so100_pickplace \
  --output runs/so100 --max-gb 2
```

Inspection fetches the Hub file inventory and `meta/info.json`, not videos.
Downloads resolve a branch/tag to its immutable Hub commit before fetching,
check the byte budget before creating the destination, and record the upstream
license, feature metadata, selected file sizes and SHA-256 hashes. Set
`--revision <commit>` to reproduce a source, `--metadata-only` to omit training
data, and `--cache-dir` to choose the Hub cache. Existing output directories are
never overwritten. The native LeRobot directory is `<output>/data`; its format
is preserved. `dataset-source.json` is provenance, not a new training-data format.

Video files can contain many episodes. Selecting a few episodes during training
does not necessarily reduce their download size. Download failures leave an
incomplete manifest; use a fresh output directory to retry.

Feature names and dimensions do not prove controller compatibility. For example,
SO-100 joint commands cannot be sent directly to a Panda end-effector controller.
The dataset inspector records available information without inventing action
units, coordinate frames or an environment pairing.

The integration order is LeRobot public-data training, a matched public
manipulation dataset/environment, and then additional policy backends. Established
training code and native checkpoint layouts remain owned by their upstream
framework. The ColorReach example remains a small integration regression test.
