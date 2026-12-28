// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Kukkiri",
    platforms: [.macOS(.v14)],
    targets: [.executableTarget(name: "Kukkiri", path: "Native", exclude: ["Resources"])]
)
