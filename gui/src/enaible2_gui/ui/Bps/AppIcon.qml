import QtQuick
import "Icons.js" as Icons
import "Util.js" as Util

// Renders one of the design's stroke icons at a given size and colour.
Image {
    id: root
    property string name: ""
    property color color: Theme.color.text
    property int size: 20

    width: size
    height: size
    sourceSize.width: size
    sourceSize.height: size
    fillMode: Image.PreserveAspectFit
    smooth: true
    source: Icons.svg(name, Util.rgb(color))
}
