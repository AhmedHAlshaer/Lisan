import AVFoundation
import Foundation

@main
struct MediaProbe {
    static func main() async {
        do {
            let url = URL(fileURLWithPath: CommandLine.arguments[1])
            let asset = AVURLAsset(url: url)
            let video = try await asset.loadTracks(withMediaType: .video)
            let audio = try await asset.loadTracks(withMediaType: .audio)
            let duration = try await asset.load(.duration).seconds
            let result: [String: Any] = [
                "hasVideo": !video.isEmpty,
                "hasAudio": !audio.isEmpty,
                "duration": duration.isFinite ? duration as Any : NSNull(),
            ]
            FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: result))
        } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
