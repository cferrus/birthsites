# The model

## Models

The Galaxy's geometry comes from a model registry, `birthsites.sampling.MODELS`. All models share the star formation history.

| Model | Bulge scale `a` | Disc scale height | Status |
|---|---|---|---|
| `nelemans04` | 0.5 kpc | 200 pc | Default |
| `korol19` | Not set | Not set | Placeholder, needs `bulge_scale` and `hz` |

`bulge_scale` is the `a` in `exp(-(r/a)²)`, not the Gaussian sigma. The sigma along each axis is `a / √2`, available as `sampler.bulge_sigma`.

## Model Features
### nelemans04

- Each system goes to the bulge or the disc in proportion to their star formation rates at `T`.
- In the disc the radius follows `R Σ(R, T)` out to 19 kpc, where the table ends. The height follows `sech²(z / 200 pc)` and the azimuth is uniform.
- The bulge is a spherical Gaussian with density `exp(-(r / 0.5 kpc)²)` and no bar.

### Tabulated star formation history

- Values between table points are interpolated linearly in `T` and `R`, and the time grid is coarse at late times.

## Validation

The sampled radii match the model's radial distribution to better than 0.3% at every tabulated time. The sampled heights match the width of the `sech²` profile to four digits. The tests run on every pull request, on the oldest supported and the newest versions of Python and the dependencies.
