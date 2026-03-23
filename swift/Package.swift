// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "AIMedicalImaging",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "AIMedicalImaging",
            path: ".",
            sources: ["AppDelegate.swift", "ContentView.swift"]
        )
    ]
)
