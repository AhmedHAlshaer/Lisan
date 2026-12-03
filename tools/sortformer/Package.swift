// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "LanguageConverterSortformer",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "sortformer", targets: ["Sortformer"])],
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            revision: "c62c3b20ad3933af90d6b6e1fa96344ce0fb82fb",
            traits: ["Diarizer"]
        ),
    ],
    targets: [
        .executableTarget(
            name: "Sortformer",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")]
        ),
    ]
)
