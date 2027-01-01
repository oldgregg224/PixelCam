//
//  PixelCamApp.swift
//  PixelCam
//
//  Application entry point locking the Pixel Camera dark Material You aesthetic.
//

import SwiftUI

@main
struct PixelCamApp: App {
    @StateObject private var viewModel = PixelCameraViewModel()

    var body: some Scene {
        WindowGroup {
            PixelCameraView(viewModel: viewModel)
                .preferredColorScheme(.dark)
                .statusBarHidden(true)
        }
    }
}
