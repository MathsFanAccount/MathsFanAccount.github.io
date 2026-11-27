---
layout: about
title: about
permalink: /
# Contact line under the name: one <span class="contact-item"> per item, with a Font Awesome icon
# (icon names: https://fontawesome.com/search?ic=free). The ">" lets the text contain ": ".
subtitle: >
  <span class="contact-item"><i class="fa-solid fa-envelope" aria-hidden="true"></i>firstname.lastname@math.univ-toulouse.fr</span>
  <span class="contact-item"><i class="fa-solid fa-location-dot" aria-hidden="true"></i>Office 1R1 - 202, Institut de Mathématiques de Toulouse</span>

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

I am a PhD student in applied mathematics at the [Institut de Mathématiques de Toulouse](https://www.math.univ-toulouse.fr/en/) (IMT) in Toulouse and the [Laboratoire Jean Kuntzmann](https://www-ljk.imag.fr/) (LJK) in Grenoble. I am supervised by [Franck Iutzeler](https://www.iutzeler.org/) (IMT), [Jérôme Malick](https://membres-ljk.imag.fr/Jerome.Malick/) (LJK) and [Quoc-Tung Le](https://tung-qle.github.io/) (UGA).

I am a member of [DAO](https://dao-ljk.imag.fr/) at Grenoble, and the [Statistics & Optimization](https://www.math.univ-toulouse.fr/fr/recherche/teams/statistiques-et-optimisation/) team at Toulouse, where [Auriane Gabaut](https://agabaut.pages.math.cnrs.fr/auriane-gabaut/) and I organize PhD students' seminar of the S&O team.

I study the concentration of the minimizers of nonconvex empirical risks in the non-asymptotic regime, and the asymptotic behaviour of stochastic gradient descent (SGD).

<h2 class="section-title">
  <a href="{{ '/news/' | relative_url }}" style="color: inherit">News</a>
</h2>

{% include news.liquid limit=true %}

<h2 class="section-title">
  <a href="{{ '/publications/' | relative_url }}" style="color: inherit">Publications</a>
</h2>

<div class="publications">

{% bibliography --group_by none --query @*[selected=true]* %}

</div>

<h2 class="section-title">
  <a href="{{ '/talks/' | relative_url }}" style="color: inherit">Talks</a>
</h2>

{% include talks.liquid %}
