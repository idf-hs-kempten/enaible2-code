pragma Singleton
import QtQuick

// Design tokens for the bag inspection UI (touch HMI, 1366x768, light, accent #3F6CB2).
// Mirrors the token set from the design; every component reads from here.
QtObject {
    readonly property QtObject color: QtObject {
        // Surfaces
        readonly property color bg: "#E6E9EE"
        readonly property color surface: "#FFFFFF"
        readonly property color surfaceAlt: "#F3F5F8"
        readonly property color surfaceSunk: "#E1E5EA"

        // Text: contrast first, no grey text. textMuted is
        // kept as a name for secondary text but is black; textSubtle only for placeholders.
        readonly property color text: "#000000"
        readonly property color textMuted: "#000000"
        readonly property color textSubtle: "#3D434B"

        // Lines
        readonly property color border: "#8F99A6"
        readonly property color borderStrong: "#5F6975"
        readonly property color divider: "#B9C1CC"

        // Brand / accent
        readonly property color accent: "#3F6CB2"
        readonly property color accentHover: "#34609F"
        readonly property color accentPress: "#2A5289"
        readonly property color accentSoft: "#E8EEF8"
        readonly property color accentBorder: "#8FAAD6"
        readonly property color accentRing: Qt.rgba(0.247, 0.424, 0.698, 0.25)

        // Semantic
        readonly property color ok: "#1E5E3A"
        readonly property color okSoft: "#E4F1EA"
        readonly property color okBorder: "#7FB896"
        readonly property color warn: "#7A4D00"
        readonly property color warnSoft: "#FBF0D6"
        readonly property color warnBorder: "#D9B35C"
        readonly property color nok: "#962A20"
        readonly property color nokSoft: "#F7E3E0"
        readonly property color nokBorder: "#D08A80"

        // Special surfaces
        readonly property color trafficBody: "#1C222B"
        readonly property color cameraPanel: "#0E1116"

        // Mask overlays (segmentation preview)
        readonly property color maskA: Qt.rgba(0.247, 0.424, 0.698, 0.45)
        readonly property color maskB: Qt.rgba(0.816, 0.541, 0.0, 0.45)
        readonly property color maskC: Qt.rgba(0.180, 0.545, 0.341, 0.45)
        readonly property color maskD: Qt.rgba(0.753, 0.224, 0.169, 0.40)
        readonly property color maskE: Qt.rgba(0.510, 0.322, 0.698, 0.45)

        readonly property color scrim: Qt.rgba(0.059, 0.090, 0.165, 0.35)
    }

    readonly property QtObject font: QtObject {
        readonly property string sans: "Inter"
        readonly property string mono: "JetBrains Mono"
    }

    // Type scale (px), tuned for 1366x768 touch readability.
    readonly property QtObject size: QtObject {
        readonly property int xs: 15
        readonly property int sm: 17
        readonly property int base: 18
        readonly property int md: 20
        readonly property int lg: 24
        readonly property int xl: 32
        readonly property int xxl: 40
        readonly property int display: 48
    }

    readonly property QtObject radius: QtObject {
        readonly property int sm: 6
        readonly property int md: 10
        readonly property int lg: 14
        readonly property int xl: 20
        readonly property int pill: 999
    }

    // Touch targets
    readonly property QtObject touch: QtObject {
        readonly property int min: 44
        readonly property int btn: 48
        readonly property int btnLg: 56
        readonly property int tab: 56
        readonly property int row: 64
    }

    readonly property QtObject screen: QtObject {
        readonly property int w: 1366
        readonly property int h: 768
    }
}
