---
layout: about
title: about
permalink: /
subtitle: >
  PhD student in mathematics,
  <a href="https://www.math.univ-toulouse.fr/en/">IMT</a> (Toulouse) &amp;
  <a href="https://www-ljk.imag.fr/">LJK</a> (Grenoble)

profile:
  align: right
  # À COMPLÉTER : ta photo. Copie-la dans assets/img/ sous un nom comme photo.jpg,
  # puis enlève le « # » au début de la ligne « image » ci-dessous.
  # image: photo.jpg
  image_circular: false # crops the image to make it circular
  # Facultatif : texte affiché sous la photo (bureau, adresse). Enlève les « # » des lignes ci-dessous pour l'afficher.
  # more_info: >
  #   <p>Bureau XXX, bâtiment 1R3</p>
  #   <p>Institut de Mathématiques de Toulouse</p>

selected_papers: false # the publication list is written in the text below, before the talks
social: true # includes social icons at the bottom of the page (see _data/socials.yml)

announcements:
  enabled: false # no news section

latest_posts:
  enabled: false # no blog
---

I am a PhD student in mathematics at the [Institut de Mathématiques de Toulouse](https://www.math.univ-toulouse.fr/en/) (IMT) and the [Laboratoire Jean Kuntzmann](https://www-ljk.imag.fr/) (LJK) in Grenoble. My PhD started in April 2026. It is supervised by [Franck Iutzeler](https://www.iutzeler.org/) (IMT), [Jérôme Malick](https://membres-ljk.imag.fr/Jerome.Malick/) (LJK) and [Quoc-Tung Le](https://tung-qle.github.io/) (LJK).

My research is theoretical. I study the concentration of the minimizers of nonconvex empirical risks in the non-asymptotic regime, and the asymptotic behaviour of stochastic gradient descent (SGD).

<!-- À COMPLÉTER : résumé de recherche plus détaillé (facultatif), en anglais, à écrire à la place de ce commentaire. -->

Before my PhD, I studied at Université de Toulouse (Licence SID, then Master MAPI3), did two research internships at IMT, and worked there for three months as a research engineer.

<h2>
  <a href="{{ '/publications/' | relative_url }}" style="color: inherit">publications</a>
</h2>

<div class="publications">

{% bibliography --group_by none --query @*[selected=true]* %}

</div>

<h2>talks</h2>

- **À la poursuite du minimum perdu... Risques empiriques et paysages non convexes** (in French).
  Forum MAPI3-SID, Université de Toulouse, November 19, 2026.
  <!-- À COMPLÉTER : lien vers les slides. Quand le dépôt des slides sera en ligne, remplace ce commentaire par : [Slides](https://mathsfanaccount.github.io/forum-mapi3-sid/) -->
- **How to handle non-convex optimization problems to obtain concentration guarantees?**
  [PhD students' seminar of the SO team](https://indico.math.cnrs.fr/event/14459/) (Statistics and Optimization), IMT, Toulouse, December 9, 2025.
- **Upcoming:** GHOST seminar, LJK / IMAG, Grenoble.
  <!-- À COMPLÉTER : titre et date de l'exposé au séminaire GHOST, puis enlève « Upcoming: » une fois l'exposé passé. -->
