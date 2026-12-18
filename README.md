# space-assets

Backup branch for the space theme's artwork. It shares no history with `main`, and GitHub Pages only
publishes `main`, so nothing here appears on the live site.

- `masters/` – full-resolution renders (3840×2160, phone hero 1440×2560, galaxy and star layers 2048×2048)
- `web/` – compressed WebP versions sized for the site; only these get copied to `main`
- `scripts/` – the generators. Every image comes from a fixed seed, so they reproduce exactly:

  ```bash
  pip install numpy pillow scipy
  cd scripts
  python3 gen.py  ../out 1.0   # hero nebula (+ phone), orbital sunrise, galaxy, star layers
  python3 gen2.py ../out 1.0   # ringed planet, lunar Earthrise, deep field
  ```

  Pass `0.25` instead of `1.0` for quick quarter-size previews.
- `previews/` – overview sheets of the full set
