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

selected_papers: false # the publication list is written in the text below
social: true # includes social icons at the bottom of the page (see _data/socials.yml)

# The news are written in the text below, right after the presentation; the theme's
# own news block (at the bottom of the page) therefore stays off.
announcements:
  enabled: false
  scrollable: true # adds a vertical scroll bar if there are more than 3 news items
  limit: 5 # number of news items shown here (all of them are on the /news/ page)

latest_posts:
  enabled: false # no blog
---

I am a PhD student in mathematics at the [Institut de Mathématiques de Toulouse](https://www.math.univ-toulouse.fr/en/) (IMT) and the [Laboratoire Jean Kuntzmann](https://www-ljk.imag.fr/) (LJK) in Grenoble. My PhD started in April 2026. It is supervised by [Franck Iutzeler](https://www.iutzeler.org/) (IMT), [Jérôme Malick](https://membres-ljk.imag.fr/Jerome.Malick/) (LJK) and [Quoc-Tung Le](https://tung-qle.github.io/) (LJK).

My research is theoretical. I study the concentration of the minimizers of nonconvex empirical risks in the non-asymptotic regime, and the asymptotic behaviour of stochastic gradient descent (SGD).

<!-- À COMPLÉTER : résumé de recherche plus détaillé (facultatif), en anglais, à écrire à la place de ce commentaire. -->

Before my PhD, I studied at Université de Toulouse (Licence SID, then Master MAPI3), did two research internships at IMT, and worked there for three months as a research engineer.

<h2>
  <a href="{{ '/news/' | relative_url }}" style="color: inherit">news</a>
</h2>

{% include news.liquid limit=true %}

<h2>
  <a href="{{ '/publications/' | relative_url }}" style="color: inherit">publications</a>
</h2>

<div class="publications">

{% bibliography --group_by none --query @*[selected=true]* %}

</div>

<h2>
  <a href="{{ '/talks/' | relative_url }}" style="color: inherit">talks</a>
</h2>

{% include talks.liquid %}
