# Simulation of Motor-Enhanced Random Motion (MERM)

Source code for the simulations in the Perspective *Directed, Brownian, and Motor-Enhanced Random Motion: Three Facets of Intracellular Transport* (Kim, Ysaguirre, Hoffman, Lyles & Macosko, *PNAS* 123:e2527001123, 2026; [doi:10.1073/pnas.2527001123](https://doi.org/10.1073/pnas.2527001123)).

Motor-enhanced random motion is a form of intracellular transport in which (1) particles interact with a mesh of cytoskeletal and other intracellular elements, (2) they move by hydrodynamic coupling with the mesh, by hopping from trap to trap, or by random movement of the traps themselves, and (3) the movement depends on cytoskeletal motors and cellular energy. `simulation.py` is a simple model of particles (here, VSV ribonucleoprotein particles, RNPs) that alternate between motor-enhanced random motion (trap hopping and moving traps) and directed motion (radial runs toward or away from the nucleus, as if along microtubules), in a 2D cell 15 µm in radius with a 5 µm nucleus. See `sim-paper.pdf` for the full description and results. An overview of the environments in which motor-enhanced random motion has been studied is in [Where motor-enhanced random motion has been studied](#where-motor-enhanced-random-motion-has-been-studied).

## Where motor-enhanced random motion has been studied

The Perspective points here for an overview of the environments in which motor-enhanced random motion (MERM) has been studied. Below are the experimental systems it discusses, plus related work from our lab, grouped from living cells to cell-free systems. The papers use many names for the phenomenon, including active diffusion, enhanced Brownian motion, athermal or superthermal motion, jiggle, diffusive-like nonthermal motion, motor-driven hum, cytoplasmic stirring and active fluctuating motion. Each entry summarizes that paper's own findings. This is a starting point, not a complete survey: suggestions are welcome as an issue or pull request.

### Bacteria, yeast and archaea

| System | What moves | Main finding | Reference |
|---|---|---|---|
| Live bacteria and yeast | Chromosomal loci | **Finding:** inhibiting ATP synthesis lowers the loci's apparent diffusion coefficient, and their motion rises more steeply with temperature than in ATP-depleted cells. This is ATP-dependent, nonthermal agitation.<br>**Open question:** whether it involves dynamic traps, as MERM does. | Weber, Spakowitz & Theriot (2012) *PNAS* 109:7338. [doi:10.1073/pnas.1119505109](https://doi.org/10.1073/pnas.1119505109). Commentary: MacKintosh (2012) *PNAS* 109:7138. [doi:10.1073/pnas.1204794109](https://doi.org/10.1073/pnas.1204794109) |
| Archaea | — | We know of no studies yet. Prokaryotes and archaea have analogs of cytoskeletal proteins, so MERM may operate in all three domains of life. | Pollard & Goldman (2018) *Cold Spring Harb Perspect Biol* 10:a030288. [doi:10.1101/cshperspect.a030288](https://doi.org/10.1101/cshperspect.a030288) |

### Fungi

| System | What moves | Main finding | Reference |
|---|---|---|---|
| The fungus *Ustilago maydis*; also mammalian COS-7 cells | Peroxisomes and lipid droplets | **In the fungus:**<br>• About 95% of these organelles move diffusively.<br>• The motion needs ATP and the bidirectional motility of early endosomes along microtubules.<br>• Together with directed transport, it spreads the organelles evenly.<br>**In COS-7 cells:** microtubules and F-actin counteract each other to distribute peroxisomes. | Lin et al. (2016) *Nat Commun* 7:11814. [doi:10.1038/ncomms11814](https://doi.org/10.1038/ncomms11814) |

### Mammalian cells: probe particles and organelles

| System | What moves | Main finding | Reference |
|---|---|---|---|
| Living fibroblasts | Engulfed microspheres, 1–3 µm | **Finding:** near the nucleus, the mean-squared displacement grows as *t*<sup>3/2</sup> at short times, then becomes ordinary or subdiffusive. The authors attribute this to microtubule-associated motors, not thermal motion.<br>**Size matters:** 1 µm beads rattle inside a cage, while 2–3 µm beads must push filaments aside to move. | Caspi, Granek & Elbaum (2000) *Phys Rev Lett* 85:5655. [doi:10.1103/physrevlett.85.5655](https://doi.org/10.1103/physrevlett.85.5655). (2002) *Phys Rev E* 66:011916. [doi:10.1103/physreve.66.011916](https://doi.org/10.1103/physreve.66.011916) |
| Living cells | Pairs of tracer particles (two-point microrheology) | Correlated fluctuations show a cytoskeleton driven by a spatially random stress field. This suggests that motors act on the surrounding network rather than pulling a particle along one fiber. | Lau et al. (2003) *Phys Rev Lett* 91:198101. [doi:10.1103/physrevlett.91.198101](https://doi.org/10.1103/physrevlett.91.198101) |
| Human muscle cells | Microbeads bound to the cytoskeleton | **Finding:** spontaneous motion is subdiffusive at short times and superdiffusive at longer times.<br>**ATP:** the intermittent rearrangements behind it depend on ATP hydrolysis. | Bursac et al. (2005) *Nat Mater* 4:557. [doi:10.1038/nmat1404](https://doi.org/10.1038/nmat1404) |
| COS-7 cells | Single-walled carbon nanotubes bound to kinesin-1 | **Short times:** motion at high frequencies is thermal.<br>**Beyond about 100 ms:** myosin-driven random "stirring", distinct from both thermal diffusion and directed transport, enhances nonspecific transport. | Fakhri et al. (2014) *Science* 344:1031. [doi:10.1126/science.1250170](https://doi.org/10.1126/science.1250170) |
| Benign and malignant cultured cells | Microinjected 100–500 nm particles (force spectrum microscopy) | **Finding:** random forces, dependent on myosin II and actin, enhance the motion of both small and large components.<br>**Malignant cells:** the forces are three times larger.<br>**Vimentin:** anchors organelles against these forces. | Guo et al. (2014) *Cell* 158:822. [doi:10.1016/j.cell.2014.06.051](https://doi.org/10.1016/j.cell.2014.06.051). Commentary: Stam & Gardel (2014) *Dev Cell* 30:365. [doi:10.1016/j.devcel.2014.08.013](https://doi.org/10.1016/j.devcel.2014.08.013) |
| COS-7 cells | Quantum dots, either free or targeted to kinesins by nanobodies | **Free quantum dots:** form two populations whose diffusion constants differ 100-fold. The slower population is held in a tighter mesh near the cell edge.<br>**Microtubules:** the subset used by kinesin-1 undulates strongly, and F-actin suppresses microtubule remodeling.<br>**In the Perspective:** Fig. 4 adapts this paper's map of the particle sizes and timescales at which motor-driven motion dominates thermal motion. | Katrukha et al. (2017) *Nat Commun* 8:14772. [doi:10.1038/ncomms14772](https://doi.org/10.1038/ncomms14772) |
| Living cells | Mitochondria | A method to detect localized mechanical impulses on single mitochondria amid thermal jitter. It links these forces to the cytoskeletal networks. | Fernández Casafuz et al. (2024) *Sci Rep* 14:23914. [doi:10.1038/s41598-024-74734-5](https://doi.org/10.1038/s41598-024-74734-5) |
| Normal breast cells and metastatic MDA-MB-231 cells (our lab) | Peroxisomes | Active cytoskeletal motion (the "hum") had to be suppressed before peroxisome motion could be used to measure viscoelasticity. This was done with blebbistatin, which inhibits myosin II, or by depleting ATP. | Smelser et al. (2015) *Biomech Model Mechanobiol* 14:1335. [doi:10.1007/s10237-015-0677-x](https://doi.org/10.1007/s10237-015-0677-x). Smelser et al. (2014) *Biophys J* 106:785a (abstract) |
| Live cells (our lab) | Peroxisomes | Our track analysis, vbTRACK, splits some tracks into a fast directed state and an approximately Brownian state, and others into several diffusive states with distinct diffusion constants. | Martin, Smelser & Holzwarth (2016) *Eur Biophys J* 45:269. [doi:10.1007/s00249-015-1091-0](https://doi.org/10.1007/s00249-015-1091-0) |

### Mammalian cells: virus particles (our lab, with Douglas Lyles)

| System | What moves | Main finding | Reference |
|---|---|---|---|
| Cells infected with vesicular stomatitis virus (VSV) | Viral nucleocapsids | Nucleocapsids spread from near the nucleus toward the cell edges, and this depends on both microtubules and actin filaments. | Yacovone et al. (2016) *J Virol* 90:6159. [doi:10.1128/jvi.00488-16](https://doi.org/10.1128/jvi.00488-16) |
| A549 cells, imaged at 100 frames/s | VSV ribonucleoprotein particles (RNPs; hydrodynamic radius 86 nm) | **Trapped (97% of particles):** they stay in traps (σ ≈ 0.06 µm) for about 1 s, then hop to traps about 0.17 µm away.<br>**Directed (3%):** these show directed runs at about 1 µm/s.<br>**Overall:** hopping dominates transport. This is the analysis shown in Fig. 3 of the Perspective. | Holzwarth et al. (2020) *Sci Rep* 10:10643. [doi:10.1038/s41598-020-66942-6](https://doi.org/10.1038/s41598-020-66942-6) |
| A549 cells | VSV RNPs | **Actin:** disrupting actin filaments enlarges the traps and increases mobility.<br>**Myosin II:** inhibiting nonmuscle myosin II shrinks the traps and decreases mobility.<br>**Dynamics:** trap size fluctuates at 1–10 Hz, depending on myosin II. | Moran et al. (2022) *J Virol* 96:e0093422. [doi:10.1128/jvi.00934-22](https://doi.org/10.1128/jvi.00934-22) |
| VSV-infected cells | VSV RNPs | Analyzes the motion within each trapped state, and the particles' directionality within and between states. | Smith et al. (2024) *Biophys J* 123:2869. [doi:10.1016/j.bpj.2024.04.025](https://doi.org/10.1016/j.bpj.2024.04.025) |
| VSV-infected cells | VSV inclusion bodies (radius ≈ 1 µm) and cellular early endosomes (≈ 300 nm) | **How they move:** from one trapped state to another, but because the traps themselves move, not by hopping.<br>**Inclusion bodies:** latrunculin A, which depolymerizes actin, enlarges their traps.<br>**Early endosomes:** their traps are unaffected by latrunculin A or nocodazole, which points to intermediate filaments. About 22% of endosome states are directed motion. | Moran et al. (2024) *PLoS One* 19:e0290672. [doi:10.1371/journal.pone.0290672](https://doi.org/10.1371/journal.pone.0290672) |

### Germ cells

| System | What moves | Main finding | Reference |
|---|---|---|---|
| Growing mammalian oocytes; also insect oocytes | Nuclear condensates (nuclear speckles, Cajal bodies, nucleoli) | **Finding:** cytoplasmic forces generated by motors reach into the nucleus and speed up collisions and coalescence of the condensates.<br>**When the forces are disrupted:** this reorganization slows, and the meiotic divisions that fertility depends on are hindered. | Al Jord et al. (2022) *Nat Commun* 13:5070. [doi:10.1038/s41467-022-32675-5](https://doi.org/10.1038/s41467-022-32675-5) |

### Cell extracts

| System | What moves | Main finding | Reference |
|---|---|---|---|
| *Xenopus laevis* egg extracts | Proteins and other molecules of different sizes (fluorescence correlation spectroscopy) | **Finding:** as the extract organizes itself into cell-like units, protein diffusion speeds up about twofold.<br>**Implication:** the arrangement of the cytoplasm, not only motors, sets how fast molecules move. | Huang, Cheng & Ferrell (2022) *Nat Commun* 13:5599. [doi:10.1038/s41467-022-33339-0](https://doi.org/10.1038/s41467-022-33339-0) |

### Reconstituted cytoskeletal networks

| System | What moves | Main finding | Reference |
|---|---|---|---|
| Actin filaments, myosin II and crosslinkers | Embedded probe particles (active and passive microrheology) | **Stiffening:** motor stresses stiffen the network nearly 100-fold, in an ATP-dependent way.<br>**Frequencies:** active and passive measurements differ at the same 1–10 Hz frequencies at which VSV RNP traps fluctuate. | Mizuno et al. (2007) *Science* 315:370. [doi:10.1126/science.1134404](https://doi.org/10.1126/science.1134404) |
| Actin–microtubule composites with myosin | 1 µm beads | **Finding:** subdiffusion at short times turns into superdiffusion at crossover times that can be tuned.<br>**Displacements:** show caged diffusion and hopping, plus directed advection.<br>**More actomyosin:** widens the superdiffusive range but slows transport overall. | Sheung et al. (2022) *Front Phys* 10:1055441. [doi:10.3389/fphy.2022.1055441](https://doi.org/10.3389/fphy.2022.1055441). Review of such systems: Gnesotto et al. (2018) *Rep Prog Phys* 81:066601. [doi:10.1088/1361-6633/aab3ed](https://doi.org/10.1088/1361-6633/aab3ed) |

### Physical analogs

| System | What moves | Main finding | Reference |
|---|---|---|---|
| A freely suspended soap film with swimming bacteria (*E. coli*) | Beads, 4.5 and 10 µm | **Finding:** motion is superdiffusive at short times and diffusive at long times. It is driven by the bacteria's collective motion, not by thermal motion.<br>**Comparison:** the mean-squared displacements resemble those of intracellular particles undergoing MERM. | Wu & Libchaber (2000) *Phys Rev Lett* 84:3017. [doi:10.1103/physrevlett.84.3017](https://doi.org/10.1103/physrevlett.84.3017) |

### Simulation (this repository)

`simulation.py` models particles like VSV RNPs in a 2D cell (see [Reproducing the paper's result](#reproducing-the-papers-result)). In it, directed motion contributes 16.4% of the distance traveled and MERM 83.6%.

### Related, but not MERM

- **Enhanced diffusion of enzymes**, driven by the enzyme's own catalysis rather than by the cytoskeleton:
  - Riedel et al. (2015) *Nature* 517:227. [doi:10.1038/nature14043](https://doi.org/10.1038/nature14043)
  - Zhang & Hess (2019), a review: *ACS Cent Sci* 5:939. [doi:10.1021/acscentsci.9b00228](https://doi.org/10.1021/acscentsci.9b00228)
  - For more, see refs. 40–46 of the Perspective.
- **Synthetic self-propelled nanomotors:** Wang et al. (2024) *Nat Commun* 15:4878. [doi:10.1038/s41467-024-49217-w](https://doi.org/10.1038/s41467-024-49217-w)

### Reviews, theory, and track-analysis methods

- **Reviews and commentary:**
  - Brangwynne et al. (2008) *J Cell Biol* 183:583. [doi:10.1083/jcb.200806149](https://doi.org/10.1083/jcb.200806149)
  - Brangwynne et al. (2009) *Trends Cell Biol* 19:423. [doi:10.1016/j.tcb.2009.04.004](https://doi.org/10.1016/j.tcb.2009.04.004)
  - Ross (2016) *Biophys J* 111:909, "The dark matter of biology". [doi:10.1016/j.bpj.2016.07.037](https://doi.org/10.1016/j.bpj.2016.07.037)
- **Theory:**
  - Wolgemuth & Sun (2020) *Mol Biol Cell* 31:2283. [doi:10.1091/mbc.e19-11-0629](https://doi.org/10.1091/mbc.e19-11-0629)
  - Ariga (2024) *Biophys Rev* 16:605. [doi:10.1007/s12551-024-01238-x](https://doi.org/10.1007/s12551-024-01238-x)
  - Chakrabarti et al. (2024) *PNAS* 121:e2405114121, on cortex-driven cytoplasmic stirring in fruit fly oocytes. [doi:10.1073/pnas.2405114121](https://doi.org/10.1073/pnas.2405114121)
- **Methods for analyzing particle tracks:**
  - Muñoz-Gil et al. (2021) *Nat Commun* 12:6253. [doi:10.1038/s41467-021-26320-w](https://doi.org/10.1038/s41467-021-26320-w)
  - Muñoz-Gil et al. (2025) *Nat Commun* 16:6749. [doi:10.1038/s41467-025-61949-x](https://doi.org/10.1038/s41467-025-61949-x)
  - Kæstel-Hansen et al. (2025) *Nat Methods* 22:1091. [doi:10.1038/s41592-025-02665-8](https://doi.org/10.1038/s41592-025-02665-8)
  - vbTRACK, our lab's Bayesian track analysis: [sourceforge.net/projects/vbtrack](https://sourceforge.net/projects/vbtrack/)

## Quick start

```
./setup.sh                 # creates venv/ and installs requirements.txt
source venv/bin/activate
python3 run.py --n_particles 20
```

This opens a live window showing the particles moving in the cell, with Play/Pause, Reset, trail and CSV-export controls.

To install by hand instead: `pip install -r requirements.txt` (numpy, scipy, matplotlib, numba, tqdm, PySide6, ipykernel).

## Reproducing the paper's result

The Perspective reports that, for particles modeled on VSV RNPs, directed motion contributes about 16.4% of the total distance traveled and motor-enhanced random motion about 83.6%. That run used 1000 particles started 7.5 µm from the center of the cell, followed for 6000 s, with directed motion 0.4% of the time (`--p_driv 0.004`, the default; derived in the appendix of `sim-paper.pdf` from the experimental observation that about 3% of 4-s tracks contain directed motion):

```
MPLBACKEND=Agg python3 run.py --headless --compute_flux --no_csv --n_particles 1000 --total_time 6000
```

It prints the average driven and diffusive (trap) distances and the driven fraction, and saves a histogram to `sim/` (without `MPLBACKEND=Agg` it also opens the histogram in a window and waits for you to close it). It takes about 10 minutes on a laptop. With 100 particles (about 1 minute) we get 23.7 µm directed vs. 121.0 µm motor-enhanced, i.e. 16.4% directed (paper: 23.63 vs. 120.16 µm), and 2.96% of 4-s windows containing directed motion.

Note: before October 2026, `--p_driv` defaulted to 0.03, i.e. the 3%-of-tracks figure used as a fraction of time. That gives about 23% of 4-s windows with directed motion and a directed share of about 35%, so results from older versions run with the default will not match the paper.

## Files

- `run.py`: command-line entry point (`python3 run.py --help` lists all options). Without `--headless` it opens the visualizer; with `--headless` it writes coordinates to `sim/coords.csv`.
- `simulation.py`: the simulation itself (calculation only; no graphics).
- `visualize.py`: the PySide6 visualizer used by `run.py`.
- `analysis.py`: analysis helpers (flux, trap sizes, displacement vs. time).
- `msd.py`: legacy mean-squared-displacement analysis; it contains hardcoded file paths from the original author's machine, so edit those before use.
- `combine-tifs.ijm`, `combine-mega-tif.ijm`: ImageJ scripts that combine TIF frame stacks. The output TIF files are large, so put all files to be combined into one folder and run `combine-tifs` on that folder; stacks named `{NAME}{NUM}` are combined in `{NUM}` order.
- `goodsell.py`, `validate_goodsell.py`: Figure 1 (see below).
- `cover_cell.py`, `cover_cell_geometry.npz`: the cover art (see below); `cover_art.py`: an earlier cover mock-up.
- `sim-paper.pdf`: write-up of the simulation and its results.

## License

MIT; see `LICENSE`.

## `goodsell.py`: diffusion in a bacterium (Figure 1)

`goodsell.py` reproduces Figure 1 of the Perspective, a Brownian dynamics simulation revisiting an in silico experiment by David Goodsell (*The Machinery of Life*, 2nd ed., p. 6).
A sugar (glucose, red) and a typical protein (GFP-sized, blue) start at opposite poles of a 1 × 2 µm bacterium and diffuse until they first meet.

```
python goodsell.py                 # -> goodsell_output/goodsell_fig1.png/.svg/.pdf (~1 min)
python goodsell.py --no-labels     # same figure without text
python goodsell.py --find-seed     # redo the seed choice from 64 runs (~2 min)
python validate_goodsell.py        # numerical validation (~2 h on 10 cores)
```

Requires `numpy`, `matplotlib`, `numba`.

### Model and assumptions

- **Model:** two spherical particles with constant diffusion coefficients in a homogeneous medium inside a reflecting capsule (1 µm wide, 2 µm long).
- **Parameters** (from the Figure 1 caption): viscosity 20 mPa·s (29× water at 37 °C), 37 °C.
- **Diffusion coefficients** come from Stokes–Einstein with hydrodynamic radii of 2.5 nm for the protein and 0.36 nm for glucose. That gives D = 4.54 and 31.55 µm²/s, which can also be set directly.
  - **GFP:** 87 µm²/s at room temperature (Swaminathan et al. 1997, *Biophys J* 72:1900) gives 2.5–2.8 nm. 83.4 µm²/s at 20 °C by analytical ultracentrifugation (Vámosi et al. 2016, *Sci Rep* 6:33022) gives 2.57 nm.
  - **Glucose:** 0.36 nm (Ribeiro et al. 2006, *J Chem Eng Data* 51:1836), derived from its measured D by Stokes–Einstein.
- **One effective viscosity for both molecules is an assumption, not a measured property of bacterial cytoplasm.** GFP in *E. coli* diffuses ~11× slower than in water, and no single effective viscosity describes all proteins (Elowitz et al. 1999, *J Bacteriol* 181:197). Crowding, specific interactions, hydrodynamic coupling and orientation-dependent binding are not represented.
- **"Encounter" is geometric:** the centres come within 2.86 nm (the encounter distance, by default the sum of the steric radii). It is not necessarily binding.
- **Radii are separate settings:**
  - hydrodynamic radii: used for Stokes–Einstein;
  - steric radii: wall exclusion;
  - encounter distance: termination.

### Numerics

- **Free diffusion:** Gaussian steps with σ = √(2 D dt) per coordinate, base step dt = 14.4 ns.
- **Walls:** a step that ends outside the accessible capsule is mirrored back across the surface, an approximation on curved walls.
- **Encounters:** checking only the straight line between steps misses contacts the Brownian path makes within a step. Our first version did this, and missed ~21% of encounters in the benchmark below. Now:
  - Steps whose straight-line approach comes within a + 8 √(2 D_rel dt) of contact are refined by Brownian-bridge bisection down to dt/2¹⁰.
  - Midpoints are drawn exactly from the bridge law, with variance D·Δt/2 per coordinate, from a separate counter-based random stream, so the base trajectory is identical at every refinement depth.
  - The first contact is then located on the finest intervals, which gives the event time and both positions.
  - Remaining approximations:
    - straight-line contact on the finest intervals (measured below);
    - free bridges within the 0.2% of refined steps that also reflect off a wall.
- **Censoring:** runs with no encounter by 10 s are reported as censored (none occurred).

### Validation (`validate_goodsell.py`; output in `goodsell_validation/`)

| Test | Result |
|---|---|
| Bridge random stream | normals: mean −0.001, variance 0.999, kurtosis 2.997; bisection to dt/2⁸ reproduces free increments (variance 0.9999 × 2 D Δt, lag-1 correlation 0.002) |
| Free diffusion | increment variance 1.001 × 2 D dt; MSD 0.99–1.00 × 6 D t |
| Walls (uniform start must stay uniform) | 0 escapes out of 400,000; occupancy by distance to the wall (bins from 1 nm) and along the axis (including the cylinder–cap joins) is uniform within noise for the sugar at dt, dt/4, dt/16 and for the protein at dt (χ² ≈ dof) |
| Free space, exact first passage, r₀ = 2a: P(T ≤ 2000 dt), exact 0.4750 | straight-line test only 0.3773 (−21%); refined, L = 2/4/6/8/10: 0.426/0.451/0.464/0.470/**0.473** (error halves every 2 levels) |
| Sphere R = 0.25 µm, fixed central target, exact mean 0.0492 s | straight-line test only: +26% (dt), +12% (dt/4); refined: **+2.1 ± 1.6%** (dt), **+1.6 ± 1.6%** (dt/4) |
| Split of D_rel (sphere R = 0.25 µm, starts ±0.15 µm on the axis, same D_p + D_s) | one mobile particle: 0.96–0.99 × V/(4π D_rel a); both mobile: 1.05–1.09 ×, unchanged at dt/4 or with equal steric radii. Consistent with the finite-size row below, and with the larger excess for mobile targets suggested by Lawley & Miles 2019, Fig. 1a |
| Finite size (sphere R = 0.25 µm, both mobile, uniform starts) | excess over V/(4π D_rel a): +4.3 ± 1.6% at a/R = 0.011, −0.9 ± 1.5% at a/R = 0.006. It shrinks with a, as expected for a finite-size correction (leading order: Lawley & Miles 2019, *J Nonlinear Sci* 29:2955) |
| Survival curves over refinement depth (capsule set A) | 5 of 512 runs change by more than 1 µs between L = 8 and 10, so the curves agree within 1% at every t |
| Censoring | exercised by the free-space benchmark, where ~52% of runs never meet within the horizon; they are counted, not dropped |
| Display independence | event time and final separation (2.860000 nm) identical for display grids of 32, 64, 128 pixels |

### Mean time to first encounter in the cell

Theory for well-mixed particles (leading order): mean = V / (4π (D_p + D_s) a) = **1.01 s**.
This is also the diffusion-limited estimate in [*Cell Biology by the Numbers*](https://book.bionumbers.org/how-many-reactions-do-enzymes-carry-out-each-second/): ~10⁹ M⁻¹s⁻¹ × ~1 nM ≈ 1 s⁻¹, "they will meet within a second on average". Here k_on = 7.8 × 10⁸ M⁻¹s⁻¹, and one molecule in 1.31 µm³ is 1.27 nM.

| Simulation (L = 10, 512 runs each, none censored) | mean ± SE |
|---|---|
| uniform random starts | **1.05 ± 0.05 s** |
| opposite-pole starts, set A (seeds 5000–5511) | 1.21 ± 0.05 s |
| opposite-pole starts, set B (seeds 200000–200511) | 1.06 ± 0.05 s |
| opposite-pole starts, A + B pooled | **1.14 ± 0.03 s** (median 0.80 s) |
| same as set A, straight-line test only (first version) | 1.39 ± 0.06 s |

- **Uniform starts:** the simulated mean agrees with theory.
- **Opposite-pole starts:** the pooled mean is 0.09 ± 0.06 s (1.5σ) above the uniform-start mean. A start lag of that size is plausible for molecules starting 1.8 µm apart, but it was not measured separately. Sets A and B differ by 2.1σ.
- **Waiting times are broad**, roughly exponential, so the median is ~0.7 × the mean.
- **Refinement convergence on set A:** going from L = 8 to L = 10 changes the mean by +0.007 ± 0.004 s.

### Illustration choices (they do not change the physics)

- The panels show 5, 10 and 15 ms, times chosen for illustration, then the complete paths up to the first encounter.
- **Seed 29:** of seeds 0–63, the run whose first encounter (1.001 s) is closest to Goodsell's "about a second" (`--find-seed`).
  - It is an illustration, not evidence for the mean.
  - The corrected method selects the same seed and draws the same figure.
- Paths are sampled every ~3.9 µs, projected onto the page and snapped to a grid 64 pixels across the cell.
  - They are sampled projections, not molecular-scale resolved paths.
  - Paths can cross on the page without the molecules touching.

## Cover art (`cover_cell.py`)

The cover image submitted with the Perspective is computed by `cover_cell.py`: a simulation, rendered in Python, not a micrograph and not AI-generated.

```
python cover_cell.py                       # -> cover_output/cover_simulated_final.png (~3 min)
python cover_cell.py --variant fade        # older parts of each RNP path more transparent
python cover_cell.py --variant numbered    # the eight RNPs labelled 1-8
```

- **Cell geometry.** `cover_cell_geometry.npz` holds two black-and-white outlines, the cell and its nucleus, and the scale (26.2 px/µm). They were traced from the middle cell of Fig. 1F of Moran et al. 2022 (*J Virol*, doi:10.1128/jvi.00934-22: A549 cells infected with VSV-PeGFP), whose 25 µm scale bar sets the scale. No pixels of the micrograph are used.
- **RNP motion.** `simulation.py`, unchanged, with the paper's settings (`p_driv` = 0.004), for 20 minutes per RNP. The model's nucleus is an ellipse fitted to the cell's, and each RNP starts 2.5 µm outside it, as in the model.
- **The cell.** Simulated fluorescence: RNPs as diffraction-limited green specks scattered through the cytoplasm, which thins toward the membrane; the nucleus as an ellipsoid with a fine random texture, with cytoplasm still fluorescing above and below it; and slight defocus blur.
- **Drawing.** Each RNP's path is drawn every 10 ms. Every hop between traps and every directed run (orange) is drawn, but only 10% of the lines within a trap, so each trap shows as a small "snowflake". The purple path is a GFP-sized protein diffusing freely for 1 s, the protein of Figure 1.
- **Choosing the eight RNPs** (an illustration choice): for each of eight start directions, 1500 RNPs are simulated (seeded). Only paths that stay inside the cell and within their own sector are kept, and the eight are chosen so that no two come within 0.8 µm of each other, each the farthest-travelling one that does. The script prints what fraction of the simulated RNPs qualified in each direction.

The layout follows a mock-up by Ludovic Autin. Everything is seeded, so the same command redraws the same image.

