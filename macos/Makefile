# Builds Sarsay.app with the Command Line Tools only (no Xcode project needed).
#
#   make            build build/Sarsay.app
#   make test       run the composer unit tests (no server needed)
#   make live-test  ask the running engine for candidates (tunnel must be up)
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

all: $(APP)

$(BIN): $(SOURCES)
	@mkdir -p $(dir $@)
	$(SWIFTC) $(SFLAGS) -framework Cocoa -framework InputMethodKit -o $@ $(SOURCES)

build/Sarsay.tiff: tools/make_icon.swift
	@mkdir -p build
	xcrun swift tools/make_icon.swift $@

build/register: tools/register.swift
	@mkdir -p build
	$(SWIFTC) $(SFLAGS) -framework Carbon -o $@ $<

$(APP): $(BIN) Info.plist build/Sarsay.tiff $(wildcard Resources/*/*)
	@mkdir -p $(APP)/Contents/Resources
	cp Info.plist $(APP)/Contents/Info.plist
	printf 'APPL????' > $(APP)/Contents/PkgInfo
	cp build/Sarsay.tiff $(APP)/Contents/Resources/
	cp -R Resources/ $(APP)/Contents/Resources/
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

.PHONY: all test live-test install uninstall clean
