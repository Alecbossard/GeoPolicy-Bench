"""Build a local gallery from the scene 100012 outputs of the three experiments."""

import argparse
from pathlib import Path
import re


PAGE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoPolicy Bench · Scène 100012</title>
<style>
  :root { color-scheme: light; background: #edf0ec; color: #17241d;
          font: 16px/1.53 system-ui, sans-serif; }
  body { margin: 0 auto; padding: 2rem clamp(1rem, 5vw, 4rem); max-width: 1160px; }
  header { border-bottom: 2px solid #264a3b; padding-bottom: 1.1rem; }
  h1 { font-size: clamp(2.2rem, 5vw, 4rem); letter-spacing: -.055em; line-height: 1; margin: .4rem 0 1rem; }
  h2 { font-size: 1.45rem; margin: 0 0 .45rem; }
  p { margin: .45rem 0 .9rem; }
  section { background: white; border: 1px solid #c8d3c9; margin-top: 1.3rem; padding: clamp(1rem, 2.5vw, 2rem); }
  img { display: block; width: auto; max-width: 100%; height: auto; margin: 1rem auto; }
  nav, .links { display: flex; flex-wrap: wrap; gap: .55rem 1.2rem; }
  a { color: #1d5b41; font-weight: 650; text-underline-offset: .17em; }
</style>
</head>
<body>
<header>
  <h1>GeoPolicy Bench</h1>
  <p>Trois expériences sur les épisodes RGB-D locaux, illustrées par la scène 100012.</p>
  <nav aria-label="Expériences">
    <a href="#reconstruction">Reconstruction</a>
    <a href="#video">Suivi vidéo</a>
    <a href="#world">Modèle du monde</a>
  </nav>
</header>
<main>
  <section id="reconstruction">
    <h2>Reconstruction de la scène statique</h2>
    <p>Profondeur mesurée, projections du maillage TSDF et du nuage brut, puis cartes d’erreur sur deux vues réservées.</p>
    <img src="reconstruction/scene_100012_depth.png" alt="Profondeur et erreur de reconstruction sur la caméra fixe et la caméra au poignet.">
    <p class="links"><a href="reconstruction/scene_100012_tsdf.ply" download>Maillage TSDF</a>
      <a href="reconstruction/scene_100012_raw.ply" download>Nuage brut</a>
      <a href="reconstruction/metrics.json">Mesures par vue</a></p>
  </section>
  <section id="video">
    <h2>Suivi du cube après occultation</h2>
    <p>Une occultation contrôlée sépare les observations initiales de la réapparition. La séquence montre les masques produits par les deux méthodes.</p>
    <img src="video/tracking.gif" alt="Séquence animée comparant le suivi SAM 2 vidéo et la segmentation image par image.">
    <p class="links"><a href="video/tracking.png">Image de la réapparition</a>
      <a href="video/summary.json">Mesures du suivi</a><a href="video/frames.jsonl">Mesures par image</a></p>
  </section>
  <section id="world">
    <h2>Trajectoires du cube sous différentes actions</h2>
    <p>Les actions partent du même état simulé. Le graphique montre les erreurs 3D à 400 ms et les déplacements latéral et vertical du cube pour chaque action.</p>
    <img src="world/world.png" alt="Erreurs des trois prédicteurs et trajectoires du cube mesurées et prédites pour cinq actions.">
    <p class="links"><a href="world/metrics.json">Mesures et baselines</a>
      <a href="world/branch_predictions.json">Prédictions par intervention</a>
      <a href="world_reference/branches.json">Actions et positions mesurées</a>
      <a href="world_reference/replay_audit.json">Vérification du rejeu</a></p>
  </section>
</main>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for target in re.findall(r'\b(?:href|src)="([^"]+)"', PAGE):
        if not target.startswith("#") and not (args.output / target).is_file():
            raise FileNotFoundError(args.output / target)
    page = args.output / "index.html"
    page.write_text(PAGE, encoding="utf-8")
    print(page.resolve())


if __name__ == "__main__":
    main()
