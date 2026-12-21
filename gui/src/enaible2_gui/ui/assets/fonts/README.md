# Bundled fonts

The application registers these unmodified static TrueType fonts before loading QML.
Both families include Regular (400), SemiBold (600), and Bold (700), matching the
weights used in the UI. The default application font is Inter; Theme.qml selects
JetBrains Mono for identifiers and numeric displays.

- Inter 4.1: https://github.com/rsms/inter/releases/tag/v4.1
  - Archive: https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip
  - Files from `extras/ttf/Inter-{Regular,SemiBold,Bold}.ttf`.
  - Original license: `Inter/LICENSE.txt`.
- JetBrains Mono 2.304: https://github.com/JetBrains/JetBrainsMono/releases/tag/v2.304
  - Archive: https://github.com/JetBrains/JetBrainsMono/releases/download/v2.304/JetBrainsMono-2.304.zip
  - Files from `fonts/ttf/JetBrainsMono-{Regular,SemiBold,Bold}.ttf`.
  - Original license: `JetBrainsMono/OFL.txt`.

Distribute the license files alongside the fonts. Loading is application-local;
no system font installation or network connection is required at runtime.
Matching font files give consistent metrics, though display scaling and platform
rasterization can still affect appearance.
