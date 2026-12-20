// Market Brain for iPhone and iPad: a thin native shell around the Market Brain web app.
// Research and paper testing only - no trading. Open source, no tracking.
import SwiftUI

@main
struct MarketBrainApp: App {
    var body: some Scene {
        WindowGroup { RootView().preferredColorScheme(.dark) }
    }
}
