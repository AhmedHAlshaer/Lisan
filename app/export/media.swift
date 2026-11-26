import AVFoundation
import Foundation

enum ExportError: Error {
    case unreadable, unsupported, muxFailed, invalidDuration
}

@main
struct ExportMedia {
    static func main() async {
        do {
            let args = CommandLine.arguments
            switch args.dropFirst().first {
            case "inspect" where args.count == 3:
                try await inspect(asset(args[2]))
            case "mux" where args.count == 5:
                try await mux(source: asset(args[2]), audio: asset(args[3]), output: args[4])
            default:
                throw ExportError.unsupported
            }
        } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func asset(_ path: String) -> AVURLAsset {
        AVURLAsset(url: URL(fileURLWithPath: path))
    }

    static func inspect(_ source: AVURLAsset) async throws {
        let duration = try await source.load(.duration).seconds
        let playable = try await source.load(.isPlayable)
        let video = try await source.loadTracks(withMediaType: .video)
        let audio = try await source.loadTracks(withMediaType: .audio)
        guard playable, duration.isFinite, duration > 0,
              let picture = video.first, let soundtrack = audio.first else {
            throw ExportError.unreadable
        }
        let videoRange = try await picture.load(.timeRange)
        let audioRange = try await soundtrack.load(.timeRange)
        let info = [
            "duration": duration,
            "videoStart": videoRange.start.seconds,
            "videoDuration": videoRange.duration.seconds,
            "audioStart": audioRange.start.seconds,
            "audioDuration": audioRange.duration.seconds,
        ]
        FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: info))
    }

    static func mux(source: AVURLAsset, audio: AVURLAsset, output: String) async throws {
        guard let picture = try await source.loadTracks(withMediaType: .video).first,
              let soundtrack = try await audio.loadTracks(withMediaType: .audio).first else {
            throw ExportError.unreadable
        }
        let timeline = AVMutableComposition()
        guard let pictureTrack = timeline.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
              let audioTrack = timeline.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw ExportError.unsupported
        }
        let videoRange = try await picture.load(.timeRange)
        try pictureTrack.insertTimeRange(videoRange, of: picture, at: videoRange.start)
        pictureTrack.preferredTransform = try await picture.load(.preferredTransform)
        let sourceDuration = try await source.load(.duration)
        let audioRange = try await soundtrack.load(.timeRange)
        let segments = try await soundtrack.load(.segments)
        guard let segment = segments.first, !segment.isEmpty else {
            throw ExportError.unreadable
        }
        // Passthrough consumes the AAC priming edit from this inserted range.
        let priming = segment.timeMapping.source.start
        let wanted = CMTimeAdd(sourceDuration, priming)
        let duration = CMTimeMinimum(wanted, audioRange.duration)
        guard duration.seconds.isFinite, abs(duration.seconds - wanted.seconds) <= 0.002 else {
            throw ExportError.invalidDuration
        }
        try audioTrack.insertTimeRange(CMTimeRange(start: audioRange.start, duration: duration), of: soundtrack, at: .zero)
        guard let session = AVAssetExportSession(asset: timeline, presetName: AVAssetExportPresetPassthrough) else {
            throw ExportError.unsupported
        }
        let target = URL(fileURLWithPath: output)
        session.shouldOptimizeForNetworkUse = true
        if #available(macOS 15.0, *) {
            try await session.export(to: target, as: .mp4)
        } else {
            try await legacyExport(session, to: target)
        }
    }

    @available(macOS, introduced: 12.0, deprecated: 15.0)
    static func legacyExport(_ session: AVAssetExportSession, to target: URL) async throws {
        session.outputFileType = .mp4
        session.outputURL = target
        await session.export()
        guard session.status == .completed else {
            throw session.error ?? ExportError.muxFailed
        }
    }
}
