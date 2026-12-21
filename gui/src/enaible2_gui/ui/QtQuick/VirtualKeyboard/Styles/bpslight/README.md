The application light keyboard style is based on the default style and SVG assets
bundled with PySide6 6.8.0.2 (Qt Virtual Keyboard). The original copyright and
license notices are preserved in the source files. Changes use the application's
light palette, Inter font, and dark SVG icons for contrast on white keys. The space
bar shows no language name: the station uses the en_US layout only (`Bps/KeyboardDock.qml`).
The unused settings cog hint is hidden on punctuation keys.
The keyboard fills 45% of the window height, keeping its full width and text size.

Keep this style in sync when upgrading Qt Virtual Keyboard. It is selected at
startup through QT_VIRTUALKEYBOARD_STYLE=bpslight; an explicit environment setting
can select another installed Qt style.
