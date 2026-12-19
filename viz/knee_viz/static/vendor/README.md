# Vendored JavaScript

The viewer pages inline these files, so they work offline (no CDN). Each library keeps its LICENSE next to it.
Do not edit them. To update one, download the npm tarball, check it against the registry's `dist.integrity`,
and replace the files and this table.

| File | Package | License | sha256 |
|---|---|---|---|
| `three/three.min.js` | three 0.128.0 (`build/three.min.js`) | MIT, `three/LICENSE` | `9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2` |
| `three/OrbitControls.js` | three 0.128.0 (`examples/js/controls/OrbitControls.js`) | MIT, `three/LICENSE` | `02bb4ade710f3e607329e37a21f098bc3ac70eb6e33daf8a65e79f4db785e7b2` |
| `d3/d3.min.js` | d3 7.9.0 (`dist/d3.min.js`) | ISC, `d3/LICENSE` | `f2094bbf6141b359722c4fe454eb6c4b0f0e42cc10cc7af921fc158fceb86539` |

Source: `https://registry.npmjs.org/three/-/three-0.128.0.tgz` and `https://registry.npmjs.org/d3/-/d3-7.9.0.tgz`.
Both tarballs matched the registry's sha512 integrity, and the files are byte-identical to the
`cdn.jsdelivr.net` URLs the pages loaded before (M3, 2026-12-16).
