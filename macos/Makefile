# Builds Sarsay.app with the Command Line Tools only (no Xcode project needed).
#
#   make            build build/Sarsay.app
#   make test       run the composer unit tests (no server needed)
#   make live-test  ask the running engine for candidates (tunnel must be up)
#   make native-test  drive the composer with the built-in engine and MODEL
#   make install    copy to ~/Library/Input Methods, restart it, register it
#   make uninstall  remove it again
#   make clean

APP      := build/Sarsay.app
BIN      := $(APP)/Contents/MacOS/Sarsay
DEST     := $(HOME)/Library/Input Methods
ARCH     ?= $(shell uname -m)
TARGET   := $(ARCH)-apple-macos13.0
SWIFTC   := xcrun swiftc
SFLAGS   := -O -swift-version 5 -target $(TARGET)
SOURCES  := $(wildcard Sources/*.swift)
CORE     := Sources/CandidateSource.swift Sources/HTTPCandidateSource.swift Sources/Composer.swift

# Native engine (Rust, ../engine-rs) linked as a static library, and its model.
# MODEL is copied into the app as Contents/Resources/sarsay.bin; without it the app
# falls back to the HTTP engine.
ENGINE     := ../engine-rs
RUST_ARCH  := $(if $(filter arm64,$(ARCH)),aarch64,$(ARCH))
RUST_TGT   := $(RUST_ARCH)-apple-darwin
LIBSARSAY  := $(ENGINE)/target/$(RUST_TGT)/release/libsarsay.a
NATIVE     := -import-objc-header $(ENGINE)/include/sarsay.h -L $(ENGINE)/target/$(RUST_TGT)/release -lsarsay
MODEL      ?= $(ENGINE)/model/sarsay.bin

all: $(APP)

$(LIBSARSAY): $(wildcard $(ENGINE)/src/*.rs) $(ENGINE)/Cargo.toml
	cd $(ENGINE) && MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --lib --target $(RUST_TGT)

$(BIN): $(SOURCES) $(LIBSARSAY)
	@mkdir -p $(dir $@)
	$(SWIFTC) $(SFLAGS) $(NATIVE) -framework Cocoa -framework InputMethodKit -o $@ $(SOURCES)

build/Sarsay.tiff: tools/make_icon.swift
	@mkdir -p build
	xcrun swift tools/make_icon.swift $@

build/register: tools/register.swift
	@mkdir -p build
	$(SWIFTC) $(SFLAGS) -framework Carbon -o $@ $<

$(APP): $(BIN) Info.plist build/Sarsay.tiff $(wildcard Resources/*/*) $(wildcard $(MODEL))
	@mkdir -p $(APP)/Contents/Resources
	cp Info.plist $(APP)/Contents/Info.plist
	printf 'APPL????' > $(APP)/Contents/PkgInfo
	cp build/Sarsay.tiff $(APP)/Contents/Resources/
	cp -R Resources/ $(APP)/Contents/Resources/
	@if [ -f "$(MODEL)" ]; then cp "$(MODEL)" $(APP)/Contents/Resources/sarsay.bin; \
	else rm -f $(APP)/Contents/Resources/sarsay.bin; \
	echo "note: no model at $(MODEL), the app will use the HTTP engine"; fi
	codesign --force --sign - --timestamp=none $(APP)
	@touch $(APP)

build/composer-tests: $(CORE) Tests/Composer/main.swift
	@mkdir -p build
	$(SWIFTC) -swift-version 5 -target $(TARGET) -o $@ $(CORE) Tests/Composer/main.swift

test: build/composer-tests
	./build/composer-tests

build/live-test: $(CORE) Tests/Live/main.swift
	@mkdir -p build
	$(SWIFTC) -swift-version 5 -target $(TARGET) -o $@ $(CORE) Tests/Live/main.swift

live-test: build/live-test
	./build/live-test

build/native-test: $(CORE) Sources/NativeCandidateSource.swift Tests/Native/main.swift $(LIBSARSAY)
	@mkdir -p build
	$(SWIFTC) -O -swift-version 5 -target $(TARGET) $(NATIVE) -o $@ $(CORE) Sources/NativeCandidateSource.swift Tests/Native/main.swift

native-test: build/native-test
	./build/native-test "$(MODEL)"

install: $(APP) build/register
	-pkill -x Sarsay
	mkdir -p "$(DEST)"
	rm -rf "$(DEST)/Sarsay.app"
	cp -R $(APP) "$(DEST)/"
	./build/register "$(DEST)/Sarsay.app"

uninstall:
	-pkill -x Sarsay
	rm -rf "$(DEST)/Sarsay.app"

clean:
	rm -rf build

.PHONY: all test live-test native-test install uninstall clean
