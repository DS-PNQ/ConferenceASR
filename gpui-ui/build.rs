fn main() {
    embed_resource::compile("conflive.rc", embed_resource::NONE).manifest_optional().unwrap();
}
