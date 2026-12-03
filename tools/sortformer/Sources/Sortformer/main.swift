import FluidAudio
import Foundation

struct Segment: Encodable {
    let start: Float
    let end: Float
    let speaker: Int
}

struct Timeline: Encodable {
    let segments: [Segment]
    let frameScores: [Float]
}

@main
struct Sortformer {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else {
            FileHandle.standardError.write(Data("Usage: sortformer MODEL AUDIO OUTPUT\n".utf8))
            exit(64)
        }

        let diarizer = OfflineSortformerDiarizer(config: .offlineV2_1, timelineConfig: .sortformerDefault)
        let model = URL(fileURLWithPath: args[1])
        try await diarizer.initialize(modelPath: model)
        let timeline = try diarizer.processComplete(audioFileURL: URL(fileURLWithPath: args[2]))
        let segments = timeline.speakers.values.flatMap { $0.finalizedSegments }.sorted().map {
            Segment(start: $0.startTime, end: $0.endTime, speaker: $0.speakerIndex)
        }
        let result = Timeline(segments: segments, frameScores: timeline.finalizedPredictions)
        try JSONEncoder().encode(result).write(to: URL(fileURLWithPath: args[3]), options: .atomic)
    }
}
